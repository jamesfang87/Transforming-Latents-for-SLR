import argparse
import json
import re
from pathlib import Path


def mirror_caption(text: str) -> str:
    """Case-preserving word-boundary swap of left <-> right."""

    def _swap(m: re.Match) -> str:
        word = m.group(0)
        low = word.lower()
        rep = "right" if low == "left" else "left"
        if word.isupper():
            return rep.upper()
        if word[0].isupper():
            return rep.capitalize()
        return rep

    return re.sub(r"\b(left|right)\b", _swap, text, flags=re.IGNORECASE)


def mirror_value(value):
    if isinstance(value, str):
        return mirror_caption(value)
    if isinstance(value, list):
        return [mirror_value(v) for v in value]
    if isinstance(value, dict):
        return {k: mirror_value(v) for k, v in value.items()}
    return value


def canonicalize_jsonl(path: Path) -> tuple[int, int]:
    """Mirrors captions and kinematics labels for left-dominant entries in place."""
    records = []
    total = 0
    swapped = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            total += 1
            kin = rec.get("kinematics", {})
            if kin.get("dominant_hand") == "left hand":
                rec["captions"] = mirror_value(rec.get("captions", []))
                rec["kinematics"] = mirror_value(kin)
                swapped += 1
            records.append(rec)

    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    tmp_path.replace(path)
    return total, swapped


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Canonicalize left-dominant caption entries to right-handed wording "
            "by swapping left <-> right."
        )
    )
    parser.add_argument(
        "--captions_jsonl",
        default="data/ASL-Citizen/captions/unique_profile_captions.jsonl",
    )
    args = parser.parse_args()

    total, swapped = canonicalize_jsonl(Path(args.captions_jsonl))
    print(f"Canonicalized {swapped}/{total} caption entries to right-handed wording.")


if __name__ == "__main__":
    main()
