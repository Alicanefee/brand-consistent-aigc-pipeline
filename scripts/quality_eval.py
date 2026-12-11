"""Speed AND quality of the fast settings: same prompts, same seeds, scored by the same checks.

    python scripts/quality_eval.py            # about 10 minutes on an L4

Writes results/quality/scores.csv, results/quality/summary.json and a contact sheet.
`clip_score` is how well the picture matches the prompt; it says little about fine detail, so look at the sheet too.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from aigc.config import brand_rules
from aigc.generators import DiffusersGenerator
from aigc.models_gpu import QwenInspector, clip_image_embeddings
from aigc.schemas import GenParams
from aigc.vlm_qa import evaluate

ROOT = Path(__file__).resolve().parents[1]
SCENES = ["on a rustic breakfast table", "on a tidy office desk", "by a window on a rainy day",
          "on a stone kitchen counter"]
SETTINGS = [  # label, kind, steps, cfg
    ("SDXL 30 steps", "sdxl", 30, 6.5),
    ("SDXL 8 steps", "sdxl", 8, 6.5),
    ("SDXL + LCM 8 steps", "sdxl-lcm", 8, 1.5),
    ("SDXL + LCM 4 steps", "sdxl-lcm", 4, 1.5),
    ("FLUX.1-schnell 4-bit 4 steps", "flux-4bit", 4, 0.0),
]
BASELINE = SETTINGS[0][0]


class Flux4Bit:
    def __init__(self):
        from diffusers import FluxPipeline, PipelineQuantizationConfig
        quant = PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                          "bnb_4bit_compute_dtype": torch.bfloat16},
            components_to_quantize=["transformer", "text_encoder_2"])
        self.pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", quantization_config=quant,
                                                 torch_dtype=torch.bfloat16).to("cuda")

    def generate(self, p: GenParams) -> Image.Image:
        return self.pipe(prompt=p.prompt, width=p.width, height=p.height, num_inference_steps=p.steps,
                         guidance_scale=0.0, max_sequence_length=256,
                         generator=torch.Generator("cpu").manual_seed(p.seed)).images[0]


def summarise(rows: list[dict]) -> dict:
    base = {(r["scene"], r["seed"]): r for r in rows if r["setting"] == BASELINE}
    out = {}
    for label in dict.fromkeys(r["setting"] for r in rows):
        mine = [r for r in rows if r["setting"] == label]
        scored = [r for r in mine if r["clip_score"] is not None]
        out[label] = {
            "images": len(mine),
            "s_per_image_median": round(statistics.median(r["seconds"] for r in mine), 2),
            "accepted_by_check": sum(r["decision"] == "accept" for r in mine),
            "clip_score_mean": round(statistics.mean(r["clip_score"] for r in scored), 4) if scored else None,
            "clip_score_better_than_baseline": sum(
                r["clip_score"] > base[(r["scene"], r["seed"])]["clip_score"] for r in scored),
            "similarity_to_baseline_mean": round(statistics.mean(r["similarity_to_baseline"] for r in mine), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "quality")
    ap.add_argument("--skip-flux", action="store_true")
    a = ap.parse_args()
    images = a.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    brand = brand_rules()
    rows, loaded, pipe = [], None, None
    for label, kind, steps, cfg in SETTINGS:
        if kind == "flux-4bit" and a.skip_flux:
            continue
        if kind != loaded:
            del pipe
            gc.collect()
            torch.cuda.empty_cache()
            pipe, loaded = Flux4Bit() if kind == "flux-4bit" else DiffusersGenerator(kind), kind
            pipe.generate(GenParams(prompt="warm-up", steps=steps, cfg=cfg))
        for i, scene in enumerate(SCENES):
            for seed in a.seeds:
                p = GenParams(prompt=f"photo of {brand['brand']['product']} {scene}, {brand['style']['positive']}",
                              negative=brand["style"]["negative"], steps=steps, cfg=cfg, seed=seed)
                t = time.perf_counter()
                image = pipe.generate(p)
                seconds = time.perf_counter() - t
                file = f"{kind}_{steps}_{i}_{seed}.png"
                image.save(images / file)
                rows.append(dict(setting=label, scene=scene, seed=seed, file=file, seconds=round(seconds, 2),
                                 prompt=p.prompt))
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    embeds = clip_image_embeddings([Image.open(images / r["file"]) for r in rows])
    where = {(r["scene"], r["seed"]): k for k, r in enumerate(rows) if r["setting"] == BASELINE}
    inspector = QwenInspector()
    for k, r in enumerate(rows):
        q = evaluate(images / r["file"], r.pop("prompt"), brand, inspector)
        r |= dict(clip_score=q.clip_score, brand_score=q.brand_score, palette_coverage=q.palette_coverage,
                  decision=q.decision, reasons=";".join(q.reasons),
                  similarity_to_baseline=round(float(embeds[k] @ embeds[where[(r["scene"], r["seed"])]]), 4))
    with (a.out / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)
    summary = dict(date=datetime.now(timezone.utc).date().isoformat(), gpu=torch.cuda.get_device_name(0),
                   seeds=a.seeds, baseline=BASELINE, settings=summarise(rows))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    labels, cell = list(summary["settings"]), 320
    sheet = Image.new("RGB", (cell * len(labels), (cell + 20) * len(SCENES)), "white")
    draw = ImageDraw.Draw(sheet)
    for r in rows:
        if r["seed"] == a.seeds[0]:
            x, y = labels.index(r["setting"]) * cell, SCENES.index(r["scene"]) * (cell + 20)
            draw.text((x + 4, y + 4), r["setting"], fill="black")
            sheet.paste(Image.open(images / r["file"]).resize((cell, cell)), (x, y + 20))
    sheet.save(a.out / "sheet.jpg", quality=88)


if __name__ == "__main__":
    main()
