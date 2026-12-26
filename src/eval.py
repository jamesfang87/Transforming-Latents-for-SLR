import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import SLRPretrainModel, TipAdapterClassifier, build_prototype_bank

# Official ASL Citizen test-set baselines (Desai et al., NeurIPS 2023)
PUBLISHED_BASELINES = {
    "ST-GCN (Pose, Desai '23)": {
        "rec@1": 0.5952,
        "rec@5": 0.8268,
        "rec@10": 0.8813,
        "mrr": 0.6997,
        "dcg": 0.7637,
    },
    "I3D (RGB, Desai '23)": {
        "rec@1": 0.6310,
        "rec@5": 0.8609,
        "rec@10": 0.9086,
        "mrr": 0.7332,
        "dcg": 0.7913,
    },
}


# =====================================================================
# 1. DATASET & PREPROCESSING
# =====================================================================
def resample_frames(skel: np.ndarray, num_frames: int = 64) -> np.ndarray:
    """Uniformly resamples (T, V, 4) -> (num_frames, V, 4)."""
    T = skel.shape[0]
    if T == num_frames:
        return skel.astype(np.float32)
    idx = np.linspace(0, T - 1, num_frames).round().astype(np.int64)
    return skel[idx].astype(np.float32)


# COCO-17 body layout (indices 0..16) followed by two 21-point hand blocks
# (left hand 17..37, right hand 38..58).
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HAND_SLICE = slice(17, 38)
RIGHT_HAND_SLICE = slice(38, 59)
COCO_LR_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def _wrist_motion_score(
    skel: np.ndarray,
    joint_idx: int,
    conf_thresh: float = 0.3,
    med_win: int = 5,
    ma_win: int = 5,
) -> float:
    """
    Smoothed wrist path length, matching the kinematic extractor in
    prep/captions.py so clip canonicalization agrees with caption handedness.
    """
    j = skel[:, joint_idx, :]
    T = len(j)
    valid = (j[:, 3] >= conf_thresh) & ((j[:, 0] != 0.0) | (j[:, 1] != 0.0))
    if int(valid.sum()) < 2:
        return 0.0

    idx = np.arange(T)
    xy = np.empty((T, 2), dtype=np.float32)
    for c in range(2):
        xy[:, c] = np.interp(idx, idx[valid], j[valid, c])

    if T >= med_win and med_win >= 3:
        pad = med_win // 2
        padded = np.pad(xy, ((pad, pad), (0, 0)), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, med_win, axis=0)
        xy = np.median(windows, axis=-1).astype(np.float32)

    if T >= ma_win and ma_win >= 3:
        pad = ma_win // 2
        kernel = np.ones(ma_win, dtype=np.float32) / ma_win
        xy[:, 0] = np.convolve(
            np.pad(xy[:, 0], pad, mode="edge"), kernel, mode="valid"
        )
        xy[:, 1] = np.convolve(
            np.pad(xy[:, 1], pad, mode="edge"), kernel, mode="valid"
        )

    if T < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum())


def is_left_handed_clip(skel: np.ndarray) -> bool:
    """Heuristically detects left-handed signing from the more active wrist."""
    return _wrist_motion_score(skel, LEFT_WRIST) > _wrist_motion_score(
        skel, RIGHT_WRIST
    )


def canonicalize_handedness(skel: np.ndarray) -> np.ndarray:
    """
    Mirrors left-handed clips horizontally so the dominant hand is always on the
    right side of the canonical skeleton. Swaps left/right body and hand joints to
    keep anatomical labels consistent after mirroring.
    """
    if not is_left_handed_clip(skel):
        return skel

    out = skel.copy()
    perm = np.arange(out.shape[1])
    for left, right in COCO_LR_PAIRS:
        perm[left], perm[right] = perm[right], perm[left]
    left_hand = perm[LEFT_HAND_SLICE].copy()
    perm[LEFT_HAND_SLICE] = perm[RIGHT_HAND_SLICE]
    perm[RIGHT_HAND_SLICE] = left_hand
    out = out[:, perm, :]

    xy = out[..., :2]
    visible = (out[..., 3] > 0.0) & (np.abs(xy).sum(axis=-1) > 0.0)
    out[..., 0] = np.where(visible, 1.0 - out[..., 0], out[..., 0])
    return out


def load_unusable(data_root: Path) -> set[str]:
    p = data_root / "unusable.json"
    if not p.exists():
        return set()
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return set(data.keys()) if isinstance(data, dict) else set(data)


def resolve_npy_path(data_root: Path, split: str, kp_file: str) -> Path | None:
    for cand in (
        data_root / "npy" / split / kp_file,
        data_root / "npy" / "full" / split / kp_file,
    ):
        if cand.exists():
            return cand
    return None


class ASLCitizenEvalDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        split: str,
        gloss_to_idx: dict[str, int],
        num_frames: int = 64,
        progress_desc: str | None = None,
    ):
        self.num_frames = num_frames
        self.samples: list[tuple[Path, int]] = []
        unusable = load_unusable(data_root)
        csv_path = data_root / "splits" / f"{split}.csv"

        with csv_path.open(newline="", encoding="utf-8") as f:
            if progress_desc is not None:
                total = sum(1 for _ in f) - 1
                f.seek(0)
            reader = csv.DictReader(f)
            rows = reader
            if progress_desc is not None:
                rows = tqdm(
                    reader,
                    desc=f"{progress_desc}: loading {split} split",
                    total=max(total, 0),
                    unit="clip",
                    dynamic_ncols=True,
                )
            for row in rows:
                kp_file = row["Keypoint file"].strip()
                gloss = row["Gloss"].strip()
                if kp_file in unusable or f"{split}/{kp_file}" in unusable:
                    continue
                if gloss not in gloss_to_idx:
                    continue
                npy_path = resolve_npy_path(data_root, split, kp_file)
                if npy_path is not None:
                    self.samples.append((npy_path, gloss_to_idx[gloss]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        path, label = self.samples[idx]
        skel = np.load(path)
        if skel.shape[1] > 59:
            skel = skel[:, :59, :]
        skel = canonicalize_handedness(skel)
        x = resample_frames(skel, self.num_frames)
        return {
            "x": torch.from_numpy(x),
            "label": torch.tensor(label, dtype=torch.long),
        }


def build_gloss_vocab(
    data_root: Path, progress_desc: str | None = None
) -> dict[str, int]:
    glosses = set()
    splits = ("train", "val", "test")
    split_iter = splits
    if progress_desc is not None:
        split_iter = tqdm(
            splits,
            desc=f"{progress_desc}: scanning splits for gloss vocabulary",
            total=len(splits),
            unit="split",
            dynamic_ncols=True,
        )
    for split in split_iter:
        csv_path = data_root / "splits" / f"{split}.csv"
        if csv_path.exists():
            with csv_path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    glosses.add(row["Gloss"].strip())
    return {g: i for i, g in enumerate(sorted(glosses))}


def load_minimal_pair_adj(
    groups_json: Path | None, gloss_to_idx: dict[str, int]
) -> torch.Tensor | None:
    """Builds a (C, C) boolean adjacency matrix for minimal-pair neighbors from groups.json."""
    if groups_json is None or not groups_json.exists():
        return None
    with groups_json.open("r", encoding="utf-8") as f:
        groups = json.load(f)

    C = len(gloss_to_idx)
    adj = torch.zeros((C, C), dtype=torch.bool)
    iter_groups = groups.values() if isinstance(groups, dict) else groups
    for grp in iter_groups:
        ids = [gloss_to_idx[g] for g in grp if g in gloss_to_idx]
        for i in ids:
            for j in ids:
                if i != j:
                    adj[i, j] = True
    return adj


# =====================================================================
# 2. METRICS (REC@1/5/10, MRR, DCG, MINIMAL-PAIR CONFUSION)
# =====================================================================
def compute_retrieval_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mp_adj: torch.Tensor | None = None,
) -> dict[str, float]:
    """
    logits: (N, C) similarity/score matrix
    labels: (N,) int64 ground-truth class indices
    """
    N = labels.size(0)
    # 1-indexed rank of the ground-truth class for each query
    gt_scores = logits.gather(1, labels.unsqueeze(1))  # (N, 1)
    ranks = (logits > gt_scores).sum(dim=1).float() + 1.0  # (N,)

    rec1 = (ranks <= 1).float().mean().item()
    rec5 = (ranks <= 5).float().mean().item()
    rec10 = (ranks <= 10).float().mean().item()
    mrr = (1.0 / ranks).mean().item()
    dcg = (1.0 / torch.log2(ranks + 1.0)).mean().item()

    metrics = {"rec@1": rec1, "rec@5": rec5, "rec@10": rec10, "mrr": mrr, "dcg": dcg}

    if mp_adj is not None:
        preds = logits.argmax(dim=1)
        wrong = preds != labels
        if wrong.any():
            mp_errors = mp_adj[labels[wrong], preds[wrong]].float().mean().item()
        else:
            mp_errors = 0.0
        metrics["mp_err_share"] = mp_errors

    return metrics


# =====================================================================
# 3. ZERO-TRAINING RAW KEYPOINT BASELINE
# =====================================================================
@torch.no_grad()
def evaluate_raw_keypoint_baseline(
    support_loader: DataLoader,
    query_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    mp_adj: torch.Tensor | None = None,
    progress_desc: str | None = None,
) -> dict[str, float]:
    """
    Simple zero-training baseline: mean-pools (x, y, z) over time into a 177-dim vector
    and classifies via cosine similarity to class prototypes.
    """
    feat_dim = 59 * 3
    proto_sum = torch.zeros(num_classes, feat_dim, device=device)
    proto_cnt = torch.zeros(num_classes, 1, device=device)

    def pool_raw(x: torch.Tensor) -> torch.Tensor:
        coords = x[..., :3]  # (B, T, 59, 3)
        conf = (x[..., 3:4] > 0.0).float()  # (B, T, 59, 1)
        mean_xyz = (coords * conf).sum(dim=1) / conf.sum(dim=1).clamp(min=1.0)
        return F.normalize(mean_xyz.reshape(x.size(0), -1), p=2, dim=-1)

    support_iter = support_loader
    if progress_desc is not None:
        support_iter = tqdm(
            support_loader,
            desc=f"{progress_desc}: building support prototypes",
            total=len(support_loader),
            unit="batch",
            dynamic_ncols=True,
        )
    for batch in support_iter:
        f = pool_raw(batch["x"].to(device))
        y = batch["label"].to(device)
        proto_sum.index_add_(0, y, f)
        proto_cnt.index_add_(0, y, torch.ones(y.size(0), 1, device=device))

    prototypes = F.normalize(proto_sum / proto_cnt.clamp(min=1.0), p=2, dim=-1)

    all_logits, all_labels = [], []
    query_iter = query_loader
    if progress_desc is not None:
        query_iter = tqdm(
            query_loader,
            desc=f"{progress_desc}: scoring query set",
            total=len(query_loader),
            unit="batch",
            dynamic_ncols=True,
        )
    for batch in query_iter:
        f = pool_raw(batch["x"].to(device))
        all_logits.append(torch.matmul(f, prototypes.T).cpu())
        all_labels.append(batch["label"])

    return compute_retrieval_metrics(
        torch.cat(all_logits), torch.cat(all_labels), mp_adj=mp_adj
    )


# =====================================================================
# 4. MODEL EVALUATION & COMPARISON TABLE
# =====================================================================
@torch.no_grad()
def evaluate_classifier(
    encoder: torch.nn.Module,
    classifier: TipAdapterClassifier,
    query_loader: DataLoader,
    device: torch.device,
    mp_adj: torch.Tensor | None = None,
    progress_desc: str | None = None,
) -> dict[str, float]:
    encoder.eval()
    classifier.eval()
    all_logits, all_labels = [], []

    query_iter = query_loader
    if progress_desc is not None:
        query_iter = tqdm(
            query_loader,
            desc=f"{progress_desc}: evaluating query set",
            total=len(query_loader),
            unit="batch",
            dynamic_ncols=True,
        )
    for batch in query_iter:
        emb = encoder(batch["x"].to(device))
        logits = classifier(emb)
        all_logits.append(logits.cpu())
        all_labels.append(batch["label"])

    return compute_retrieval_metrics(
        torch.cat(all_logits), torch.cat(all_labels), mp_adj=mp_adj
    )


def print_comparison_table(results: dict[str, dict[str, float]]):
    header = f"{'Model':<32} | {'Rec@1':>7} | {'Rec@5':>7} | {'Rec@10':>7} | {'MRR':>7} | {'DCG':>7} | {'MP Err%':>7}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        mp_str = f"{m['mp_err_share']*100:6.2f}%" if "mp_err_share" in m else "    N/A"
        print(
            f"{name:<32} | {m['rec@1']*100:6.2f}% | {m['rec@5']*100:6.2f}% | "
            f"{m['rec@10']*100:6.2f}% | {m['mrr']:7.4f} | {m['dcg']:7.4f} | {mp_str}"
        )
    print("=" * len(header) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SkateFormer SLR model against baselines on ASL-Citizen."
    )
    parser.add_argument("--data_root", default="data/ASL-Citizen")
    parser.add_argument(
        "--checkpoint",
        default="",
        help="Path to trained SLRPretrainModel .pt checkpoint",
    )
    parser.add_argument("--eval_split", default="test", choices=["val", "test"])
    parser.add_argument(
        "--groups_json",
        default="",
        help="Optional path to Minimal-Pairs/splits/groups.json",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--emb_dim", type=int, default=256)
    parser.add_argument(
        "--num_subcenters",
        type=int,
        default=2,
        help="ArcFace sub-centers per class used during training",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.1, help="Tip-Adapter cache weight"
    )
    parser.add_argument("--beta", type=float, default=5.5, help="Tip-Adapter sharpness")
    parser.add_argument("--skip_raw_baseline", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root)

    gloss_to_idx = build_gloss_vocab(data_root, progress_desc="Eval setup")
    num_classes = len(gloss_to_idx)
    print(f"Loaded vocabulary: {num_classes} glosses | Eval split: {args.eval_split}")

    mp_adj = load_minimal_pair_adj(
        Path(args.groups_json) if args.groups_json else None, gloss_to_idx
    )

    support_ds = ASLCitizenEvalDataset(
        data_root, "train", gloss_to_idx, progress_desc="Eval setup"
    )
    query_ds = ASLCitizenEvalDataset(
        data_root, args.eval_split, gloss_to_idx, progress_desc="Eval setup"
    )
    support_loader = DataLoader(
        support_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    query_loader = DataLoader(
        query_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    results = dict(PUBLISHED_BASELINES)

    # 1. Zero-training raw keypoint baseline
    if not args.skip_raw_baseline:
        print("Running Raw Keypoint Prototype Baseline...")
        stage_start = time.perf_counter()
        results["Raw Keypoints (Zero-Train)"] = evaluate_raw_keypoint_baseline(
            support_loader,
            query_loader,
            num_classes,
            device,
            mp_adj=mp_adj,
            progress_desc="Raw keypoint baseline",
        )
        print(f"Raw keypoint baseline took {time.perf_counter() - stage_start:.1f}s")

    # 2. SkateFormer (Prototypes Only vs. Tip-Adapter)
    if args.checkpoint and Path(args.checkpoint).exists():
        print(f"Loading checkpoint from {args.checkpoint}...")
        model = SLRPretrainModel(
            num_classes=num_classes,
            emb_dim=args.emb_dim,
            num_subcenters=args.num_subcenters,
        ).to(device)
        ckpt = torch.load(args.checkpoint, map_location=device)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state, strict=False)

        print("Building support prototype bank...")
        stage_start = time.perf_counter()
        prototypes, cache_keys, cache_labels = build_prototype_bank(
            model.encoder,
            support_loader,
            num_classes,
            args.emb_dim,
            device,
            desc="SkateFormer: encoding support set",
        )
        print(f"Prototype bank built in {time.perf_counter() - stage_start:.1f}s")

        # Baseline A: Pure prototypes (no Tip-Adapter cache)
        proto_clf = TipAdapterClassifier(prototypes).to(device)
        stage_start = time.perf_counter()
        results["SkateFormer (Prototypes Only)"] = evaluate_classifier(
            model.encoder,
            proto_clf,
            query_loader,
            device,
            mp_adj=mp_adj,
            progress_desc="SkateFormer prototypes only",
        )
        print(
            f"SkateFormer prototypes-only eval took "
            f"{time.perf_counter() - stage_start:.1f}s"
        )

        # Model B: Prototypes + Tip-Adapter cache
        # tip_clf = TipAdapterClassifier(
        #     prototypes, cache_keys, cache_labels, beta=args.beta, alpha=args.alpha
        # ).to(device)
        # stage_start = time.perf_counter()
        # results["SkateFormer + Tip-Adapter"] = evaluate_classifier(
        #     model.encoder,
        #     tip_clf,
        #     query_loader,
        #     device,
        #     mp_adj=mp_adj,
        #     progress_desc="SkateFormer + Tip-Adapter",
        # )
        # print(
        #     f"SkateFormer Tip-Adapter eval took "
        #     f"{time.perf_counter() - stage_start:.1f}s"
        # )
    else:
        print("[INFO] No --checkpoint provided; showing baselines only.")

    print_comparison_table(results)


if __name__ == "__main__":
    main()
