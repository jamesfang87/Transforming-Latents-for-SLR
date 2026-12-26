import argparse
import csv
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from eval import (
    ASLCitizenEvalDataset,
    build_gloss_vocab,
    canonicalize_handedness,
    evaluate_classifier,
    load_minimal_pair_adj,
    load_unusable,
    resolve_npy_path,
)
from model import SLRPretrainModel, TipAdapterClassifier, build_prototype_bank


# =====================================================================
# 1. TWO-VIEW SKELETON AUGMENTATIONS FOR (T, 59, 4)
# =====================================================================
def temporal_crop_resample(
    skel: np.ndarray, num_frames: int = 64, min_ratio: float = 0.8
) -> np.ndarray:
    """Randomly crops a temporal window [min_ratio, 1.0] and resamples to num_frames."""
    T = skel.shape[0]
    if T <= 2:
        idx = np.linspace(0, max(T - 1, 0), num_frames).round().astype(np.int64)
        return skel[idx].astype(np.float32)

    crop_len = max(2, int(round(T * random.uniform(min_ratio, 1.0))))
    start = random.randint(0, T - crop_len)
    end = start + crop_len - 1
    idx = np.linspace(start, end, num_frames).round().astype(np.int64)
    return skel[idx].astype(np.float32)


def augment_skeleton(skel: np.ndarray, num_frames: int = 64) -> np.ndarray:
    """
    Produces one augmented view of shape (num_frames, 59, 4).
    Preserves zero-confidence / undetected joints.
    """
    x = temporal_crop_resample(skel, num_frames=num_frames, min_ratio=0.8).copy()
    valid = (x[..., 3] > 0.0) & (np.abs(x[..., :3]).sum(axis=-1) > 0.0)

    # 1. Random 2D in-plane rotation around (0.5, 0.5), scale, and shift
    angle = math.radians(random.uniform(-10.0, 10.0))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    scale = random.uniform(0.9, 1.1)
    shift_x = random.uniform(-0.04, 0.04)
    shift_y = random.uniform(-0.04, 0.04)

    cx, cy = 0.5, 0.5
    dx = x[..., 0] - cx
    dy = x[..., 1] - cy
    x[..., 0] = (dx * cos_a - dy * sin_a) * scale + cx + shift_x
    x[..., 1] = (dx * sin_a + dy * cos_a) * scale + cy + shift_y
    x[..., 2] = x[..., 2] * scale

    # 2. Mild Gaussian coordinate jitter (simulates pose-estimator noise)
    x[..., :3] += np.random.normal(0.0, 0.005, size=x[..., :3].shape).astype(np.float32)

    # 3. Random joint dropout (5% of detected joints zeroed out)
    drop_mask = np.random.rand(*valid.shape) < 0.05
    keep = valid & (~drop_mask)
    x[~keep] = 0.0

    return x


# =====================================================================
# 2. TRAINING DATASET
# =====================================================================
class ASLCitizenTrainDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        gloss_to_idx: dict[str, int],
        text_emb_map: dict[str, torch.Tensor] | None = None,
        num_frames: int = 64,
    ):
        self.num_frames = num_frames
        self.text_emb_map = text_emb_map
        self.samples: list[tuple[Path, str, int]] = []

        unusable = load_unusable(data_root)
        csv_path = data_root / "splits" / "train.csv"

        with csv_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                kp_file = row["Keypoint file"].strip()
                gloss = row["Gloss"].strip()
                if kp_file in unusable or f"train/{kp_file}" in unusable:
                    continue
                if gloss not in gloss_to_idx:
                    continue
                npy_path = resolve_npy_path(data_root, "train", kp_file)
                if npy_path is not None:
                    self.samples.append(
                        (npy_path, Path(kp_file).stem, gloss_to_idx[gloss])
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        path, clip_id, label = self.samples[idx]
        skel = np.load(path)
        if skel.shape[1] > 59:
            skel = skel[:, :59, :]
        skel = canonicalize_handedness(skel)

        x_q = augment_skeleton(skel, self.num_frames)
        x_k = augment_skeleton(skel, self.num_frames)

        item = {
            "x_q": torch.from_numpy(x_q),
            "x_k": torch.from_numpy(x_k),
            "label": torch.tensor(label, dtype=torch.long),
        }

        if self.text_emb_map is not None:
            emb = self.text_emb_map.get(clip_id)
            if emb is not None:
                # If multiple paraphrases (K, D) are stored, randomly pick one per step
                if emb.ndim == 2:
                    emb = emb[random.randint(0, emb.size(0) - 1)]
                item["text_emb"] = emb.float()
            else:
                # Fallback zero vector if a clip is missing from the lookup table
                sample_emb = next(iter(self.text_emb_map.values()))
                dim = sample_emb.shape[-1]
                item["text_emb"] = torch.zeros(dim, dtype=torch.float32)

        return item


# =====================================================================
# 3. COSINE LR SCHEDULE WITH LINEAR WARMUP
# =====================================================================
def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def append_log_record(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


# =====================================================================
# 4. MAIN TRAINING LOOP
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Train SkateFormer SLRPretrainModel on ASL-Citizen."
    )
    parser.add_argument("--data_root", default="data/ASL-Citizen")
    parser.add_argument(
        "--groups_json", default="", help="Path to Minimal-Pairs/splits/groups.json"
    )
    parser.add_argument(
        "--text_emb_pt",
        default="",
        help="Optional path to precomputed caption embeddings .pt",
    )
    parser.add_argument("--save_dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--emb_dim", type=int, default=256)
    parser.add_argument(
        "--num_subcenters",
        type=int,
        default=2,
        help="ArcFace sub-centers per class (e.g. 1 standard, 2 handedness)",
    )
    parser.add_argument("--text_dim", type=int, default=768)
    parser.add_argument("--queue_size", type=int, default=8192)
    parser.add_argument("--w_arcface", type=float, default=1.0)
    parser.add_argument("--w_moco", type=float, default=0.5)
    parser.add_argument("--w_text", type=float, default=0.5)
    parser.add_argument(
        "--val_every",
        type=int,
        default=5,
        help="Run prototype validation every N epochs",
    )
    parser.add_argument(
        "--val_every_after",
        type=int,
        default=15,
        help="Validate every epoch from this epoch onward",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=2,
        help="Number of micro-batches to accumulate before an optimizer step",
    )
    parser.add_argument(
        "--resume",
        default="",
        help="Path to checkpoint (.pt) to resume or fine-tune from",
    )
    parser.add_argument(
        "--weights_only",
        action="store_true",
        help="Load only model weights (for fine-tuning with a new LR/schedule)",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported(including_emulation=False))
        else torch.float16
    )

    data_root = Path(args.data_root)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    gloss_to_idx = build_gloss_vocab(data_root)
    num_classes = len(gloss_to_idx)
    print(
        f"Vocab size: {num_classes} glosses | Device: {device} | AMP: {amp_dtype if use_amp else 'off'}"
    )

    mp_adj = load_minimal_pair_adj(
        Path(args.groups_json) if args.groups_json else None, gloss_to_idx
    )
    if mp_adj is not None:
        mp_adj = mp_adj.to(device)
        print(
            f"Loaded minimal-pair adjacency matrix: {int(mp_adj.sum().item()) // 2} pairs"
        )

    text_emb_map = None
    text_dim = args.text_dim
    if args.text_emb_pt and Path(args.text_emb_pt).exists():
        text_emb_map = torch.load(args.text_emb_pt, map_location="cpu")
        sample_emb = next(iter(text_emb_map.values()))
        text_dim = sample_emb.shape[-1]
        print(f"Loaded {len(text_emb_map)} caption embeddings (dim={text_dim})")
    else:
        print(
            "[INFO] No --text_emb_pt provided; training without TextAlignmentHead loss."
        )

    train_ds = ASLCitizenTrainDataset(
        data_root, gloss_to_idx, text_emb_map=text_emb_map
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=True,
    )

    # Support (train, unaugmented) and query (val) loaders for periodic evaluation
    support_ds = ASLCitizenEvalDataset(data_root, "train", gloss_to_idx)
    val_ds = ASLCitizenEvalDataset(data_root, "val", gloss_to_idx)
    support_loader = DataLoader(
        support_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    model = SLRPretrainModel(
        num_classes=num_classes,
        emb_dim=args.emb_dim,
        text_dim=text_dim,
        queue_size=args.queue_size,
        w_arcface=args.w_arcface,
        w_moco=args.w_moco,
        w_text=args.w_text if text_emb_map is not None else 0.0,
        num_subcenters=args.num_subcenters,
    ).to(device)

    assert args.grad_accum >= 1, "--grad_accum must be at least 1"
    effective_batch_size = args.batch_size * args.grad_accum
    print(
        f"Micro-batch size: {args.batch_size} | Grad accumulation: {args.grad_accum} | "
        f"Effective batch size: {effective_batch_size}"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    scheduler = build_cosine_warmup_scheduler(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(use_amp and amp_dtype == torch.float16)
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = save_dir / "train_log.jsonl"
    append_log_record(
        log_path,
        {
            "event": "run_start",
            "run_id": run_id,
            "time": utc_now(),
            "args": vars(args),
            "num_classes": num_classes,
            "device": str(device),
            "amp_dtype": str(amp_dtype) if use_amp else "off",
            "effective_batch_size": effective_batch_size,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
        },
    )
    print(f"Logging metrics to {log_path}")

    start_epoch = 1
    best_rec1 = -1.0
    last_val_metrics = {}

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        last_val_metrics = ckpt.get("val_metrics") or {}

        if args.weights_only:
            # Fine-tuning: keep fresh optimizer, scheduler, and scaler with CLI --lr/--epochs
            best_rec1 = ckpt.get(
                "best_rec1", ckpt.get("val_metrics", {}).get("rec@1", -1.0)
            )
            print(
                f"Loaded weights from {args.resume} (epoch {ckpt.get('epoch', '?')}) "
                f"for fine-tuning | baseline Rec@1: {best_rec1*100:.2f}%"
            )
        else:
            # Full resume: restore optimizer, scaler, epoch, and scheduler position
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if "scaler" in ckpt:
                scaler.load_state_dict(ckpt["scaler"])

            start_epoch = ckpt.get("epoch", 0) + 1
            best_rec1 = ckpt.get(
                "best_rec1", ckpt.get("val_metrics", {}).get("rec@1", -1.0)
            )

            if "scheduler" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler"])
            else:
                # Backward-compatible fast-forward for checkpoints saved before this edit
                scheduler.last_epoch = (start_epoch - 1) * steps_per_epoch

            print(
                f"Resumed full training state from {args.resume} "
                f"(starting at epoch {start_epoch}/{args.epochs}, best Rec@1: {best_rec1*100:.2f}%)"
            )

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.monotonic()
        model.train()
        running = {"loss": 0.0, "arcface": 0.0, "moco": 0.0, "text": 0.0}
        train_correct1 = 0
        train_correct5 = 0
        train_total = 0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:03d}/{args.epochs}",
            leave=False,
        )

        n_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(pbar, start=1):
            x_q = batch["x_q"].to(device, non_blocking=True)
            x_k = batch["x_k"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            text_emb = (
                batch["text_emb"].to(device, non_blocking=True)
                if "text_emb" in batch
                else None
            )

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(x_q, x_k, labels, text_emb=text_emb, mp_adj=mp_adj)
                loss = out["loss"]

            with torch.no_grad():
                logits = model.arcface.cosine_scores(out["q_emb"].float())
                k = min(5, logits.size(1))
                topk = logits.topk(k, dim=1).indices
                train_correct1 += int((topk[:, 0] == labels).sum().item())
                train_correct5 += int(
                    (topk == labels.unsqueeze(1)).any(dim=1).sum().item()
                )
                train_total += labels.size(0)

            # Scale by the number of micro-batches in the current accumulation
            # window so the effective gradient matches one full-batch update.
            window_start = ((step - 1) // args.grad_accum) * args.grad_accum + 1
            window_end = min(window_start + args.grad_accum - 1, n_batches)
            accum_size = window_end - window_start + 1
            scaler.scale(loss / accum_size).backward()

            if step == window_end:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            for k in running:
                running[k] += out[k].item()

            if step % 10 == 0 or step == n_batches:
                pbar.set_postfix(
                    loss=f"{running['loss'] / step:.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )

        pbar.close()
        n_steps = len(train_loader)
        avg_losses = {k: v / n_steps for k, v in running.items()}
        train_acc1 = train_correct1 / max(train_total, 1)
        train_acc5 = train_correct5 / max(train_total, 1)
        lr_now = scheduler.get_last_lr()[0]
        epoch_seconds = time.monotonic() - epoch_start
        append_log_record(
            log_path,
            {
                "event": "epoch",
                "run_id": run_id,
                "time": utc_now(),
                "epoch": epoch,
                "total_epochs": args.epochs,
                "lr": lr_now,
                "epoch_seconds": round(epoch_seconds, 3),
                "loss": avg_losses["loss"],
                "arcface": avg_losses["arcface"],
                "moco": avg_losses["moco"],
                "text": avg_losses["text"],
                "train_acc@1": train_acc1,
                "train_acc@5": train_acc5,
            },
        )
        print(
            f"Epoch {epoch:03d}/{args.epochs} | lr={lr_now:.2e} | "
            f"loss={avg_losses['loss']:.4f} "
            f"(arc={avg_losses['arcface']:.4f}, "
            f"moco={avg_losses['moco']:.4f}, "
            f"text={avg_losses['text']:.4f}) | "
            f"train_acc@1={train_acc1*100:.2f}% "
            f"train_acc@5={train_acc5*100:.2f}%"
        )

        # Periodic validation on val split using prototype bank
        best_updated = False
        should_validate = (
            epoch % args.val_every == 0
            or epoch >= args.val_every_after
            or epoch == args.epochs
        )
        if should_validate:
            prototypes, _, _ = build_prototype_bank(
                model.encoder, support_loader, num_classes, args.emb_dim, device
            )
            proto_clf = TipAdapterClassifier(prototypes).to(device)
            metrics = evaluate_classifier(
                model.encoder,
                proto_clf,
                val_loader,
                device,
                mp_adj=mp_adj.cpu() if mp_adj is not None else None,
            )
            print(
                f"  [VAL] Rec@1: {metrics['rec@1']*100:.2f}% | "
                f"Rec@5: {metrics['rec@5']*100:.2f}% | "
                f"MRR: {metrics['mrr']:.4f}"
            )

            best_updated = metrics["rec@1"] > best_rec1
            if best_updated:
                best_rec1 = metrics["rec@1"]
            last_val_metrics = metrics
            append_log_record(
                log_path,
                {
                    "event": "validation",
                    "run_id": run_id,
                    "time": utc_now(),
                    "epoch": epoch,
                    "metrics": metrics,
                    "best_rec1": best_rec1,
                    "best_updated": best_updated,
                },
            )

        ckpt_payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_rec1": best_rec1,
            "val_metrics": last_val_metrics,
        }
        torch.save(ckpt_payload, save_dir / "skateformer_last.pt")

        if best_updated:
            torch.save(ckpt_payload, save_dir / "skateformer_best.pt")
            print(f"  -> Saved new best checkpoint (Rec@1: {best_rec1*100:.2f}%)")


if __name__ == "__main__":
    main()
