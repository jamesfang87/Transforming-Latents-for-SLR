import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def mean_pool(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return F.normalize(summed / counts, p=2, dim=-1)


@torch.no_grad()
def encode_texts(
    texts: list[str],
    model_name: str,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(**enc)
            emb = mean_pool(out.last_hidden_state, enc["attention_mask"])

        all_embs.append(emb.cpu())

        if (i // batch_size + 1) % 50 == 0 or (i + batch_size) >= len(texts):
            print(f"Encoded {min(i + batch_size, len(texts))}/{len(texts)} captions...")

    return torch.cat(all_embs, dim=0)


def main():
    parser = argparse.ArgumentParser(
        description="Encode synthetic motion captions into clip_text_embeddings.pt."
    )
    parser.add_argument(
        "--captions_jsonl",
        default="data/ASL-Citizen/captions/unique_profile_captions.jsonl",
    )
    parser.add_argument(
        "--clip_index_json", default="data/ASL-Citizen/captions/clip_to_cache_key.json"
    )
    parser.add_argument(
        "--output_pt", default="data/ASL-Citizen/captions/clip_text_embeddings.pt"
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train"],
        help="Splits to include in the lookup table",
    )
    parser.add_argument(
        "--model_name", default="sentence-transformers/all-mpnet-base-v2"
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_length", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load clip_id -> cache_key mapping for the requested splits
    with Path(args.clip_index_json).open("r", encoding="utf-8") as f:
        split_index = json.load(f)

    clip_to_key: dict[str, str] = {}
    for split in args.splits:
        if split in split_index:
            clip_to_key.update(split_index[split])
        else:
            print(f"[WARN] Split '{split}' not found in {args.clip_index_json}")

    needed_keys = set(clip_to_key.values())
    print(
        f"Loaded {len(clip_to_key)} clips across {args.splits} ({len(needed_keys)} unique cache keys)."
    )

    # 2. Load captions for needed cache keys (last entry wins if duplicates exist in JSONL)
    key_to_captions: dict[str, list[str]] = {}
    with Path(args.captions_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = rec["cache_key"]
            if key in needed_keys and rec.get("captions"):
                key_to_captions[key] = rec["captions"]

    print(
        f"Matched {len(key_to_captions)}/{len(needed_keys)} unique keys in {args.captions_jsonl}."
    )

    # 3. Flatten captions for batched GPU encoding
    flat_keys: list[str] = []
    flat_texts: list[str] = []
    for key, captions in key_to_captions.items():
        for cap in captions:
            flat_keys.append(key)
            flat_texts.append(cap)

    print(
        f"Encoding {len(flat_texts)} total caption strings with {args.model_name} on {device}..."
    )
    flat_embs = encode_texts(
        flat_texts, args.model_name, args.batch_size, args.max_length, device
    )

    # 4. Group back into key -> (K, D) float16 tensors
    grouped: dict[str, list[torch.Tensor]] = defaultdict(list)
    for key, emb in zip(flat_keys, flat_embs):
        grouped[key].append(emb)

    key_to_tensor: dict[str, torch.Tensor] = {
        key: torch.stack(embs, dim=0).half() for key, embs in grouped.items()
    }

    # 5. Map clip_id -> (K, D) float16 tensor for ASLCitizenTrainDataset
    clip_emb_map: dict[str, torch.Tensor] = {}
    missing_clips = 0
    for clip_id, key in clip_to_key.items():
        if key in key_to_tensor:
            clip_emb_map[clip_id] = key_to_tensor[key]
        else:
            missing_clips += 1

    out_path = Path(args.output_pt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(clip_emb_map, out_path)

    sample = next(iter(clip_emb_map.values()))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Saved {len(clip_emb_map)} clip embeddings (shape={tuple(sample.shape)}, dtype={sample.dtype}) "
        f"to {out_path} ({size_mb:.1f} MB). Missing clips: {missing_clips}."
    )


if __name__ == "__main__":
    main()
