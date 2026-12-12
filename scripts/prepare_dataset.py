"""data/raw + data/licenses.csv -> data/lora/train and data/lora/holdout.

Refuses to run if any photo has no licence record. The holdout photos are never trained on:
lora_eval.py compares generated images with them, so the score cannot just reward copying.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageOps

from aigc.config import brand_rules

ROOT = Path(__file__).resolve().parents[1]
# "permission": the owner of the photos agreed in writing; source_url and author name the owner.
ALLOWED = {"own", "permission", "CC0-1.0", "CC-BY-4.0", "public-domain"}
HOLDOUT_EVERY = 6  # every 6th photo, about 17 %


def validate(raw: Path, table: Path, low: int = 20, high: int = 40) -> list[dict]:
    with table.open(encoding="utf-8-sig", newline="") as fh:
        rows = {r["file"].strip(): r for r in csv.DictReader(fh)}
    files = sorted(p.name for p in raw.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    problems = []
    if not low <= len(files) <= high:
        problems.append(f"need {low}-{high} photos, found {len(files)}")
    for f in files:
        r = rows.get(f)
        if r is None:
            problems.append(f"{f}: no row in licenses.csv")
            continue
        if r["license"].strip() not in ALLOWED:
            problems.append(f"{f}: licence '{r['license']}' is not one of {sorted(ALLOWED)}")
        elif r["license"].strip() != "own" and not (r["source_url"].strip() and r["author"].strip()):
            problems.append(f"{f}: source_url and author are required unless licence is 'own'")
        if not r["caption"].strip():
            problems.append(f"{f}: caption is empty")
    problems += [f"{f}: listed in licenses.csv but the photo is missing" for f in rows if f not in files]
    if problems:
        raise SystemExit("Dataset is not ready:\n- " + "\n- ".join(problems))
    return [rows[f] for f in files]


def prepare(raw: Path, table: Path, out: Path, size: int = 1024, **limits) -> tuple[int, int]:
    rows, b = validate(raw, table, **limits), brand_rules()["brand"]
    if out.exists():
        for sub in ("train", "holdout"):
            shutil.rmtree(out / sub, ignore_errors=True)
    counts = {"train": 0, "holdout": 0}
    for i, r in enumerate(rows):
        split = "holdout" if i % HOLDOUT_EVERY == HOLDOUT_EVERY - 1 else "train"
        folder = out / split
        folder.mkdir(parents=True, exist_ok=True)
        with Image.open(raw / r["file"].strip()) as im:
            if min(im.size) < size:
                print(f"warning: {r['file']} is {im.size}, smaller than {size}px; it will be upscaled")
            # saving a fresh copy also drops EXIF, including the GPS position in phone photos
            clean = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (size, size), Image.LANCZOS)
        name = f"{i:03d}.png"
        clean.save(folder / name)
        with (folder / "metadata.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"file_name": name,
                                 "text": f"photo of {b['trigger']} {b['product']}, {r['caption'].strip()}"}) + "\n")
        counts[split] += 1
    return counts["train"], counts["holdout"]


if __name__ == "__main__":
    import argparse

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--licenses", type=Path, default=ROOT / "data/licenses.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data/lora")
    a = ap.parse_args()
    train, hold = prepare(a.raw, a.licenses, a.out)
    print(f"{train} training photos, {hold} holdout photos in {a.out}")
