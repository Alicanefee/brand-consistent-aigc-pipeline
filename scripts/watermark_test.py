"""How much editing does the invisible watermark survive? Runs on CPU.

    python scripts/watermark_test.py                    # synthetic textures
    python scripts/watermark_test.py outputs/samples/*.png
"""
from __future__ import annotations

import csv
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from aigc.governance import WATERMARK, add_watermark, bit_accuracy, read_watermark

ROOT = Path(__file__).resolve().parents[1]


def jpeg(im, q):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return Image.open(buf).convert("RGB")


def crop(im, share):
    w, h = im.size
    return im.crop((int(w * share), int(h * share), w, h))


ATTACKS = {
    "none": lambda im: im,
    "JPEG quality 90": lambda im: jpeg(im, 90),
    "JPEG quality 70": lambda im: jpeg(im, 70),
    "JPEG quality 50": lambda im: jpeg(im, 50),
    "resize to 50% and back": lambda im: im.resize((im.width // 2, im.height // 2)).resize(im.size),
    "resize to 50%": lambda im: im.resize((im.width // 2, im.height // 2)),
    "crop 10% from top and left": lambda im: crop(im, 0.10),
    "brightness +20%": lambda im: ImageEnhance.Brightness(im).enhance(1.2),
    "rotate 2 degrees": lambda im: im.rotate(2),
    "blur radius 2": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
}


def synthetic(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    layers = [np.asarray(Image.fromarray(rng.integers(20, 236, (n, n, 3), dtype=np.uint8)).resize((1024, 1024), Image.BICUBIC),
                         dtype=float) for n in (8, 64, 256)]
    return Image.fromarray(np.clip(0.6 * layers[0] + 0.25 * layers[1] + 0.15 * layers[2], 0, 255).astype(np.uint8))


def main() -> None:
    files = [Path(p) for p in sys.argv[1:]]
    images = [Image.open(p).convert("RGB") for p in files] or [synthetic(i) for i in range(10)]
    source = "generated" if files else "synthetic"
    rows = []
    for method in ("dwtDct", "dwtDctSvd"):
        marked = [add_watermark(im, method=method) for im in images]
        for name, attack in ATTACKS.items():
            bits = [bit_accuracy(read_watermark(attack(m), method=method)) for m in marked]
            rows.append(dict(date=datetime.now(timezone.utc).date().isoformat(), images=len(images), source=source,
                             method=method, attack=name, read_perfectly=sum(b == 1.0 for b in bits),
                             mean_bit_accuracy=round(sum(bits) / len(bits), 3)))
            print(f"{method:10} {name:28} {rows[-1]['read_perfectly']:>2}/{len(images)}  bits {rows[-1]['mean_bit_accuracy']}")
    out = ROOT / "results" / f"watermark_{source}.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
