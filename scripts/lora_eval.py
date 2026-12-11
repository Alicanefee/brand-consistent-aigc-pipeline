"""Same prompts, same seeds, LoRA off and on. Writes a grid, raw scores and a summary.

    python scripts/lora_eval.py --lora outputs/lora/pytorch_lora_weights.safetensors
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from aigc.config import brand_rules, pipeline_config
from aigc.generators import DiffusersGenerator
from aigc.models_gpu import QwenInspector, clip_image_embeddings
from aigc.schemas import GenParams
from aigc.vlm_qa import evaluate

ROOT = Path(__file__).resolve().parents[1]
SCENES = ["on a rustic breakfast table", "on a tidy office desk", "by a window on a rainy day",
          "on a stone kitchen counter"]
METRICS = ("similarity_to_brand", "clip_score", "brand_score", "palette_coverage")


def summarise(rows: list[dict]) -> dict:
    """Paired comparison: each LoRA image against the no-LoRA image with the same prompt and seed."""
    out = {}
    for m in METRICS:
        pairs: dict = {}
        for r in rows:
            if r[m] is not None:
                pairs.setdefault((r["scene"], r["seed"]), {})[r["lora"]] = r[m]
        full = [p for p in pairs.values() if len(p) == 2]
        if full:
            out[m] = {"pairs": len(full),
                      "without_lora": round(sum(p["off"] for p in full) / len(full), 4),
                      "with_lora": round(sum(p["on"] for p in full) / len(full), 4),
                      "lora_better_in": sum(p["on"] > p["off"] for p in full)}
    out["accepted_by_gate"] = {k: sum(r["decision"] == "accept" for r in rows if r["lora"] == k) for k in ("off", "on")}
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--holdout", type=Path, default=ROOT / "data/lora/holdout")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "lora")
    a = ap.parse_args()
    holdout = [Image.open(p).convert("RGB") for p in sorted(a.holdout.glob("*.png"))]
    if not holdout:
        raise SystemExit("no holdout photos; run scripts/prepare_dataset.py first")
    (a.out / "images").mkdir(parents=True, exist_ok=True)

    brand, gen = brand_rules(), pipeline_config()["generation"]
    b = brand["brand"]
    pipe = DiffusersGenerator("sdxl", lora=a.lora)
    rows = []
    for scene in SCENES:
        for seed in a.seeds:
            for lora, scale in (("off", 0.0), ("on", gen["lora_scale"])):
                p = GenParams(prompt=f"photo of {b['trigger']} {b['product']} {scene}, {brand['style']['positive']}",
                              negative=brand["style"]["negative"], steps=gen["steps"], cfg=gen["cfg"],
                              seed=seed, lora_scale=scale)
                path = a.out / "images" / f"{SCENES.index(scene)}_{seed}_{lora}.png"
                pipe.generate(p).save(path)
                rows.append(dict(scene=scene, seed=seed, lora=lora, file=path.name, prompt=p.prompt))
    del pipe  # make room for the VLM
    gc.collect()
    torch.cuda.empty_cache()

    reference = clip_image_embeddings(holdout)
    images = clip_image_embeddings([Image.open(a.out / "images" / r["file"]) for r in rows])
    similarity = (images @ reference.T).mean(dim=1).tolist()
    inspector = QwenInspector()
    for r, sim in zip(rows, similarity):
        q = evaluate(a.out / "images" / r["file"], r.pop("prompt"), brand, inspector)
        r |= dict(similarity_to_brand=round(sim, 4), clip_score=q.clip_score, brand_score=q.brand_score,
                  palette_coverage=q.palette_coverage, decision=q.decision, reasons=";".join(q.reasons))

    with (a.out / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)
    summary = dict(date=datetime.now(timezone.utc).date().isoformat(), gpu=torch.cuda.get_device_name(0),
                   seeds=a.seeds, lora_scale=gen["lora_scale"], holdout_photos=len(holdout), **summarise(rows))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    cell = 256
    grid = Image.new("RGB", (cell * 2, (cell + 4) * len(SCENES) + 24), "white")
    draw = ImageDraw.Draw(grid)
    draw.text((8, 6), f"without LoRA (seed {a.seeds[0]})", fill="black")
    draw.text((cell + 8, 6), "with LoRA (same seed)", fill="black")
    for i in range(len(SCENES)):
        for j, lora in enumerate(("off", "on")):
            im = Image.open(a.out / "images" / f"{i}_{a.seeds[0]}_{lora}.png").resize((cell, cell))
            grid.paste(im, (j * cell, 24 + i * (cell + 4)))
    grid.save(a.out / "grid.jpg", quality=88)


if __name__ == "__main__":
    main()
