import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import re
import time
import httpx
from pathlib import Path
import numpy as np
from openai import APIStatusError, AsyncOpenAI, RateLimitError

# =====================================================================
# 1. COCO-17 BODY INDICES (Valid for both (T, 59, 4) and (T, 133, 4))
# =====================================================================
JOINTS = {
    "nose": 0,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_wrist": 9,
    "right_wrist": 10,
}

PHON_COLS = [
    "Handshape.2.0",
    "SelectedFingers.2.0",
    "Flexion.2.0",
    "FlexionChange.2.0",
    "Spread.2.0",
    "SpreadChange.2.0",
    "ThumbPosition.2.0",
    "ThumbContact.2.0",
    "SignType.2.0",
    "Movement.2.0",
    "RepeatedMovement.2.0",
    "MajorLocation.2.0",
    "MinorLocation.2.0",
    "SecondMinorLocation.2.0",
    "Contact.2.0",
    "NonDominantHandshape.2.0",
    "UlnarRotation.2.0",
]

SYSTEM_PROMPT = """You are a sign language linguistics assistant converting structured 3D skeleton kinematics and phonological parameters into concise, natural-language motion descriptions for contrastive representation learning.

Input format: A JSON object mapping each `cache_key` to a sign's kinematic and phonological profile.

Rules:
1. ONLY describe physical details present in each entry's JSON. Never invent facial expressions, mouthing, gaze, or handshape details unless explicitly provided in `phonology`.
2. If `phonology` and the raw kinematic fields conflict (for example, on handedness or location), trust `phonology` as ground truth and use the kinematics only for dominant hand (left vs. right) and motion flow.
3. Do NOT mention the English gloss or meaning of the sign.
4. For EVERY `cache_key` in the input, produce exactly 3 distinct, natural-sounding paraphrases (1–2 sentences each) that vary sentence structure and vocabulary while preserving the exact spatial, temporal, and handshape facts.
5. Emphasize discriminative cues that separate minimal pairs: handshape, selected fingers, start/end body-part locations, contact, movement direction, symmetry, and repetition.
6. Return ONLY a strictly valid JSON object (double-quoted keys and strings, no trailing commas) with the exact same keys as the input, mapping each `cache_key` to a list of 3 strings:
   {"<cache_key_1>": ["...", "...", "..."], "<cache_key_2>": ["...", "...", "..."]}"""


# =====================================================================
# 2. RPM PACER
# =====================================================================
class AsyncRPMLimiter:
    def __init__(self, rpm: float):
        self.min_interval = 60.0 / max(rpm, 0.1)
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                await asyncio.sleep(self._next_allowed - now)
            self._next_allowed = time.monotonic() + self.min_interval


# =====================================================================
# 3. LOAD SPLITS & UNUSABLE CLIPS
# =====================================================================
def load_unusable(data_root: Path) -> set[str]:
    unusable_path = data_root / "unusable.json"
    if not unusable_path.exists():
        return set()
    with unusable_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return set(data.keys()) if isinstance(data, dict) else set(data)


def resolve_npy_path(data_root: Path, split: str, kp_file: str) -> Path | None:
    for candidate in (
        data_root / "npy" / split / kp_file,
        data_root / "npy" / "full" / split / kp_file,
    ):
        if candidate.exists():
            return candidate
    return None


def load_split_rows(data_root: Path, splits: list[str]) -> list[dict]:
    unusable = load_unusable(data_root)
    rows = []

    for split in splits:
        csv_path = data_root / "splits" / f"{split}.csv"
        if not csv_path.exists():
            print(f"[WARN] Missing split CSV: {csv_path}")
            continue

        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                kp_file = row["Keypoint file"].strip()
                rel_key = f"{split}/{kp_file}"
                if kp_file in unusable or rel_key in unusable:
                    continue

                npy_path = resolve_npy_path(data_root, split, kp_file)
                if npy_path is None:
                    continue

                phon = {
                    col.replace(".2.0", ""): row[col].strip()
                    for col in PHON_COLS
                    if col in row
                    and row[col]
                    and row[col].strip().lower() not in {"", "na", "n/a", "none"}
                }

                rows.append(
                    {
                        "split": split,
                        "clip_id": Path(kp_file).stem,
                        "gloss": row["Gloss"].strip(),
                        "npy_path": npy_path,
                        "phon": phon,
                    }
                )
    return rows


# =====================================================================
# 4. NOISE-HARDENED KINEMATIC EXTRACTOR FOR (T, 59|133, 4)
# =====================================================================
def valid_points(
    skel: np.ndarray, joint_idx: int, conf_thresh: float = 0.3
) -> np.ndarray:
    j = skel[:, joint_idx, :]
    mask = (j[:, 3] >= conf_thresh) & ((j[:, 0] != 0.0) | (j[:, 1] != 0.0))
    return j[mask, :2].astype(np.float32)


def clean_joint_trajectory(
    skel: np.ndarray,
    joint_idx: int,
    conf_thresh: float = 0.3,
    med_win: int = 5,
    ma_win: int = 5,
) -> tuple[np.ndarray | None, np.ndarray]:
    """
    Interpolates missing frames to preserve temporal alignment, removes
    single-frame outlier spikes via rolling median, and smooths jitter
    via moving average.
    """
    j = skel[:, joint_idx, :]  # (T, 4)
    T = len(j)
    valid = (j[:, 3] >= conf_thresh) & ((j[:, 0] != 0.0) | (j[:, 1] != 0.0))
    if int(valid.sum()) < 2:
        return None, valid

    # 1. Linearly interpolate missing frames
    idx = np.arange(T)
    xy = np.empty((T, 2), dtype=np.float32)
    for c in range(2):
        xy[:, c] = np.interp(idx, idx[valid], j[valid, c])

    # 2. Rolling median filter (kills single-frame teleportation spikes)
    if T >= med_win and med_win >= 3:
        pad = med_win // 2
        padded = np.pad(xy, ((pad, pad), (0, 0)), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, med_win, axis=0)
        xy = np.median(windows, axis=-1).astype(np.float32)

    # 3. Moving average (kills high-frequency jitter before path_length / velocity)
    if T >= ma_win and ma_win >= 3:
        pad = ma_win // 2
        kernel = np.ones(ma_win, dtype=np.float32) / ma_win
        xy[:, 0] = np.convolve(np.pad(xy[:, 0], pad, mode="edge"), kernel, mode="valid")
        xy[:, 1] = np.convolve(np.pad(xy[:, 1], pad, mode="edge"), kernel, mode="valid")

    return xy, valid


def extract_kinematics(
    skel: np.ndarray,
    phon: dict | None = None,
    conf_thresh: float = 0.3,
    coarse: bool = False,
) -> dict:
    lw, lw_valid = clean_joint_trajectory(skel, JOINTS["left_wrist"], conf_thresh)
    rw, rw_valid = clean_joint_trajectory(skel, JOINTS["right_wrist"], conf_thresh)

    ls_pts = valid_points(skel, JOINTS["left_shoulder"], conf_thresh)
    rs_pts = valid_points(skel, JOINTS["right_shoulder"], conf_thresh)
    nose_pts = valid_points(skel, JOINTS["nose"], conf_thresh)

    # Median body anchors resist outlier frames
    ls = (
        np.median(ls_pts, axis=0)
        if len(ls_pts)
        else np.array([0.6, 0.45], dtype=np.float32)
    )
    rs = (
        np.median(rs_pts, axis=0)
        if len(rs_pts)
        else np.array([0.4, 0.45], dtype=np.float32)
    )
    nose = (
        np.median(nose_pts, axis=0)
        if len(nose_pts)
        else np.array([0.5, 0.25], dtype=np.float32)
    )

    shoulder_width = float(np.linalg.norm(ls - rs) + 1e-6)
    chest = 0.5 * (ls + rs) + np.array([0.0, 0.35 * shoulder_width], dtype=np.float32)
    forehead = nose - np.array([0.0, 0.25 * shoulder_width], dtype=np.float32)
    chin = nose + np.array([0.0, 0.25 * shoulder_width], dtype=np.float32)

    anchors = {
        "forehead": forehead,
        "chin/face": chin,
        "chest": chest,
        "left shoulder": ls,
        "right shoulder": rs,
    }

    def nearest_zone(pt: np.ndarray) -> str:
        dists = {k: np.linalg.norm(pt - v) / shoulder_width for k, v in anchors.items()}
        best_zone, best_dist = min(dists.items(), key=lambda kv: kv[1])
        return (
            f"near the {best_zone}"
            if best_dist < 0.65
            else "in neutral space in front of the torso"
        )

    def path_length(traj: np.ndarray | None) -> float:
        if traj is None or len(traj) < 2:
            return 0.0
        return float(
            np.linalg.norm(np.diff(traj, axis=0), axis=-1).sum() / shoulder_width
        )

    def net_direction(start_pt: np.ndarray, end_pt: np.ndarray) -> str:
        delta = (end_pt - start_pt) / shoulder_width
        dx, dy = float(delta[0]), float(delta[1])
        if np.hypot(dx, dy) < 0.20:
            return "remains mostly in place"
        dirs = []
        if dy < -0.15:
            dirs.append("upward")
        elif dy > 0.15:
            dirs.append("downward")
        if dx > 0.15:
            dirs.append("to the signer's left")
        elif dx < -0.15:
            dirs.append("to the signer's right")
        return "moves " + " and ".join(dirs) if dirs else "shifts slightly"

    def count_oscillations(traj: np.ndarray | None) -> int:
        if traj is None or len(traj) < 6:
            return 1
        vel = np.diff(traj, axis=0)
        axis = int(np.argmax(np.var(traj, axis=0)))
        v = vel[:, axis]
        if len(v) >= 5:
            v = np.convolve(v, np.ones(5) / 5, mode="valid")
        sign_changes = int(np.sum(np.diff(np.sign(v)) != 0))
        return max(1, sign_changes // 2)

    l_len, r_len = path_length(lw), path_length(rw)
    active_thresh = 0.35

    if (
        r_len > active_thresh
        and l_len > active_thresh
        and lw is not None
        and rw is not None
    ):
        handedness = "two-handed"
        # Compare velocities only on frames where BOTH wrists were detected
        both_valid = lw_valid & rw_valid
        vel_mask = both_valid[:-1] & both_valid[1:]
        if int(vel_mask.sum()) >= 4:
            lv_y = np.diff(lw[:, 1])[vel_mask]
            rv_y = np.diff(rw[:, 1])[vel_mask]
            vy_corr = (
                float(np.corrcoef(lv_y, rv_y)[0, 1])
                if (np.std(lv_y) > 1e-6 and np.std(rv_y) > 1e-6)
                else 0.0
            )
        else:
            vy_corr = 0.0
        symmetry = (
            "symmetric"
            if vy_corr > 0.4
            else ("alternating" if vy_corr < -0.4 else "asymmetric")
        )
        dom_traj, dom_name = (rw, "right hand") if r_len >= l_len else (lw, "left hand")
    elif r_len >= l_len:
        handedness, symmetry, dom_traj, dom_name = (
            "one-handed",
            "none",
            rw,
            "right hand",
        )
    else:
        handedness, symmetry, dom_traj, dom_name = "one-handed", "none", lw, "left hand"

    # Median start/end windows (first & last 5 frames) resist endpoint glitches
    if dom_traj is not None and len(dom_traj) >= 2:
        win = min(5, len(dom_traj))
        start_pt = np.median(dom_traj[:win], axis=0)
        end_pt = np.median(dom_traj[-win:], axis=0)
        start_loc = nearest_zone(start_pt)
        end_loc = nearest_zone(end_pt)
        traj_desc = net_direction(start_pt, end_pt)
    else:
        start_loc, end_loc, traj_desc = "unknown", "unknown", "remains mostly in place"

    profile = {
        "handedness": handedness,
        "symmetry": symmetry,
        "dominant_hand": dom_name,
        "start_location": start_loc,
        "end_location": end_loc,
        "trajectory": traj_desc,
    }

    if not coarse:
        reps = count_oscillations(dom_traj)
        max_len = max(l_len, r_len)
        profile["movement_extent"] = (
            "large" if max_len > 1.8 else ("moderate" if max_len > 0.8 else "small")
        )
        profile["repetitions"] = "repeated" if reps >= 2 else "single"

    if phon:
        profile["phonology"] = phon

    return profile


def make_cache_key(gloss: str, kinematics: dict) -> str:
    payload = json.dumps({"gloss": gloss, "kinematics": kinematics}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# =====================================================================
# 5. BATCHED GENERATION + JSON REPAIR & PARTIAL SALVAGE
# =====================================================================
def validate_batch_response(
    raw_content: str,
    expected_keys: list[str],
    min_captions: int = 1,
) -> tuple[dict[str, list[str]], list[str]]:
    text = raw_content.strip()

    # 1. Strip markdown fences if the model wrapped the JSON
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    # 2. Remove trailing commas before } or ]
    text = re.sub(r",\s*([}\]])", r"\1", text)

    parsed = {}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            parsed = obj
    except json.JSONDecodeError:
        # 3. Fallback: salvage individual valid "key": ["...", "..."] entries
        for key in expected_keys:
            m = re.search(rf'"{re.escape(key)}"\s*:\s*(\[.*?\])', text, flags=re.DOTALL)
            if m:
                try:
                    arr = json.loads(re.sub(r",\s*\]", "]", m.group(1)))
                    if isinstance(arr, list):
                        parsed[key] = arr
                except json.JSONDecodeError:
                    pass

    valid: dict[str, list[str]] = {}
    missing: list[str] = []

    for key in expected_keys:
        val = parsed.get(key)
        if isinstance(val, list):
            cleaned = [c.strip() for c in val if isinstance(c, str) and c.strip()]
            if len(cleaned) >= min_captions:
                valid[key] = cleaned
                continue
        missing.append(key)

    return valid, missing


async def generate_batch(
    client: AsyncOpenAI,
    model: str,
    sem: asyncio.Semaphore,
    limiter: AsyncRPMLimiter,
    batch_profiles: dict[str, dict],
    max_retries: int = 5,
) -> tuple[dict[str, list[str]], list[str]]:
    expected_keys = list(batch_profiles.keys())

    async with sem:
        for attempt in range(max_retries):
            await limiter.acquire()
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    temperature=0.7,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Convert these {len(expected_keys)} sign profiles into 3 varied motion descriptions each. "
                                f"Include every key in your JSON output:\n\n"
                                f"{json.dumps(batch_profiles, separators=(',', ':'))}"
                            ),
                        },
                    ],
                )
                content = resp.choices[0].message.content or "{}"
                return validate_batch_response(content, expected_keys)

            except (RateLimitError, APIStatusError) as e:
                status = getattr(e, "status_code", None)
                if status in {429, 503, 504}:
                    wait_s = 15 * (2**attempt) + random.uniform(1.0, 5.0)
                    print(
                        f"[{status}] Backing off {wait_s:.1f}s (attempt {attempt + 1}/{max_retries})"
                    )
                    await asyncio.sleep(wait_s)
                    continue
                print(f"[API ERROR {status}] {e}")
                break
            except Exception as e:
                wait_s = 4 * (2**attempt) + random.uniform(0.5, 2.0)
                print(
                    f"[ERROR] Batch failed (attempt {attempt + 1}/{max_retries}): {e}"
                )
                if attempt < max_retries - 1:
                    await asyncio.sleep(wait_s)

    return {}, expected_keys


# =====================================================================
# 6. MAIN PIPELINE
# =====================================================================
async def run_pipeline(args: argparse.Namespace):
    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profiles_jsonl = out_dir / "unique_profile_captions.jsonl"
    clip_index_json = out_dir / "clip_to_cache_key.json"

    print(f"Loading splits {args.splits} from {data_root}...")
    rows = load_split_rows(data_root, args.splits)
    print(f"Found {len(rows)} usable clips with .npy files.")

    unique_profiles: dict[str, dict] = {}
    clip_to_key: dict[str, dict[str, str]] = {s: {} for s in args.splits}

    for idx, row in enumerate(rows):
        skel = np.load(row["npy_path"])
        kin = extract_kinematics(
            skel,
            phon=row["phon"],
            conf_thresh=args.conf_thresh,
            coarse=args.coarse_dedup,
        )
        key = make_cache_key(row["gloss"], kin)

        clip_to_key[row["split"]][row["clip_id"]] = key
        if key not in unique_profiles:
            unique_profiles[key] = kin

        if (idx + 1) % 10000 == 0:
            print(f"Processed {idx + 1}/{len(rows)} skeletons...")

    with clip_index_json.open("w", encoding="utf-8") as f:
        json.dump(clip_to_key, f)

    print(f"Compressed {len(rows)} clips -> {len(unique_profiles)} unique profiles.")

    done_keys = set()
    if profiles_jsonl.exists():
        with profiles_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_keys.add(json.loads(line)["cache_key"])

    pending_keys = [k for k in unique_profiles if k not in done_keys]
    total_reqs = (len(pending_keys) + args.batch_size - 1) // args.batch_size
    print(
        f"Already completed: {len(done_keys)} | Remaining: {len(pending_keys)} (~{total_reqs} requests)"
    )

    if not pending_keys:
        print("All profiles already generated!")
        return

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY or API_KEY in your environment.")

    http_client = httpx.AsyncClient(
        http2=False,
        limits=httpx.Limits(max_connections=25, max_keepalive_connections=0),
        timeout=httpx.Timeout(180.0, connect=30.0),
    )

    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        http_client=http_client,
        max_retries=0,
    )

    sem = asyncio.Semaphore(args.concurrency)
    limiter = AsyncRPMLimiter(args.rpm)

    for pass_num in range(1, args.max_passes + 1):
        if not pending_keys:
            break

        batches = [
            {k: unique_profiles[k] for k in pending_keys[i : i + args.batch_size]}
            for i in range(0, len(pending_keys), args.batch_size)
        ]
        print(
            f"\n--- Pass {pass_num}/{args.max_passes}: {len(pending_keys)} profiles across {len(batches)} batches ---"
        )

        tasks = [
            generate_batch(client, args.model, sem, limiter, batch) for batch in batches
        ]

        next_pending: list[str] = []
        saved_this_pass = 0

        with profiles_jsonl.open("a", encoding="utf-8") as out_f:
            for batch_idx, coro in enumerate(asyncio.as_completed(tasks), start=1):
                valid_map, missing_keys = await coro
                for key, captions in valid_map.items():
                    record = {
                        "cache_key": key,
                        "kinematics": unique_profiles[key],
                        "captions": captions,
                    }
                    out_f.write(json.dumps(record) + "\n")
                    saved_this_pass += 1
                out_f.flush()

                if missing_keys:
                    next_pending.extend(missing_keys)
                    print(
                        f"[WARN] Batch {batch_idx}/{len(batches)}: {len(valid_map)} ok, {len(missing_keys)} missing/invalid"
                    )
                elif batch_idx % 10 == 0 or batch_idx == len(batches):
                    print(
                        f"Batch {batch_idx}/{len(batches)} complete | Saved this pass: {saved_this_pass}"
                    )

        pending_keys = next_pending

    if pending_keys:
        print(
            f"\nFinished with {len(pending_keys)} unresolved profiles. Re-run to resume."
        )
    else:
        print(
            f"\nDone! Saved captions to {profiles_jsonl} and clip mapping to {clip_index_json}."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate noise-hardened, batched motion captions using Gemini."
    )
    parser.add_argument(
        "--data_root", default="data/ASL-Citizen", help="Corpus directory"
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Splits to process",
    )
    parser.add_argument(
        "--output_dir", default="data/ASL-Citizen/captions", help="Output directory"
    )
    parser.add_argument(
        "--conf_thresh", type=float, default=0.3, help="Minimum keypoint confidence"
    )
    parser.add_argument(
        "--coarse_dedup",
        action="store_true",
        help="Drop movement_extent & repetitions to cut unique profiles",
    )
    parser.add_argument(
        "--model", default="gemini-3.5-flash-lite", help="Gemini model ID"
    )
    parser.add_argument(
        "--batch_size", type=int, default=15, help="Unique profiles per API request"
    )
    parser.add_argument(
        "--rpm", type=float, default=180.0, help="Max requests per minute"
    )
    parser.add_argument(
        "--concurrency", type=int, default=20, help="Max in-flight requests"
    )
    parser.add_argument(
        "--max_passes",
        type=int,
        default=3,
        help="Retry passes for dropped/invalid keys",
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run_pipeline(parse_args()))
