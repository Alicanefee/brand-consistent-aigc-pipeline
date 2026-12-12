"""BytePlus Seed 2.0 Pro as the checker on 16 drawn test images whose truth is known (cup yes/no, text yes/no).

    ARK_API_KEY=... python scripts/seed_check_bench.py results/byteplus/seed_check_thinking_off.json off
    ARK_API_KEY=... python scripts/seed_check_bench.py results/byteplus/seed_check_thinking_on.json on

Uses the pipeline's own checklist (vlm_qa.observe), at 1, 4 and 8 requests at once. Answers are scored against
the drawing. "on" leaves the model's default reasoning; "off" turns it off.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aigc.config import brand_rules  # noqa: E402
from aigc.models_gpu import SeedInspector  # noqa: E402
from aigc.vlm_qa import observe  # noqa: E402

MODEL = "seed-2-0-pro-260328"


def draw(i: int) -> tuple[Image.Image, bool, bool]:
    cup, text = bool(i & 1), bool(i & 2)
    bg = [(235, 225, 210), (200, 215, 225), (225, 230, 200), (240, 240, 240)][(i >> 2) & 3]
    im = Image.new("RGB", (768, 768), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 520, 768, 768], fill=tuple(c - 40 for c in bg))  # table
    if cup:
        d.rectangle([290, 300, 470, 520], fill=(250, 250, 248), outline=(70, 50, 40), width=5)
        d.arc([450, 350, 540, 460], -90, 90, fill=(70, 50, 40), width=10)
        d.ellipse([240, 505, 520, 545], outline=(70, 50, 40), width=5)
    else:
        d.ellipse([280, 420, 480, 520], fill=(200, 120, 60))  # a pastry, no cup
    if text:
        d.text((60, 60), "SALE 50% OFF", fill=(200, 20, 20), font=ImageFont.load_default(size=72))
    return im, cup, text


def main() -> None:
    out_path, mode = sys.argv[1], sys.argv[2]
    insp = SeedInspector.__new__(SeedInspector)  # skip the local CLIP / NSFW models: only the checklist is timed
    from aigc.byteplus import ArkClient
    insp.client, insp.model, insp.thinking = ArkClient(), MODEL, {"on": None, "off": False}[mode]
    brand, data = brand_rules(), [draw(i) for i in range(16)]

    def one(i: int) -> dict:
        im, cup, text = data[i]
        t = time.perf_counter()
        try:
            o = observe(insp, im, brand)
        except Exception as exc:
            return dict(i=i, s=round(time.perf_counter() - t, 2), error=str(exc)[:200])
        return dict(i=i, s=round(time.perf_counter() - t, 2), cup=cup, text=text,
                    product_visible=o.product_visible, no_unwanted_text=o.no_unwanted_text)

    runs = []
    for c in (1, 4, 8):
        t = time.perf_counter()
        with ThreadPoolExecutor(c) as pool:
            rows = list(pool.map(one, range(len(data))))
        wall = time.perf_counter() - t
        ok = [r for r in rows if "error" not in r]
        runs.append(dict(concurrency=c, ok=len(ok), failed=len(rows) - len(ok), wall_s=round(wall, 1),
                         images_per_min=round(60 * len(rows) / wall, 2),
                         median_s=round(statistics.median(r["s"] for r in rows), 2),
                         cup_correct=sum(r["product_visible"] == r["cup"] for r in ok),
                         text_correct=sum(r["no_unwanted_text"] == (not r["text"]) for r in ok), rows=rows))
        print({k: v for k, v in runs[-1].items() if k != "rows"}, flush=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(dict(model=MODEL, thinking=mode, images="16 drawn images, truth known",
                                              runs=runs), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
