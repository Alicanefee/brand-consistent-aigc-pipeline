"""Try BytePlus ModelArk. Without --live it only prints the request: nothing is sent or billed.

    python scripts/byteplus_demo.py image "Sonbahar için kahvaltı masasında fincan"
    python scripts/byteplus_demo.py image "..." --ref my_cup.jpg --live
    python scripts/byteplus_demo.py video outputs/cup.png --live
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from aigc import blocklist, prompts
from aigc.byteplus import ArkClient, SeedreamGenerator, image_cost
from aigc.config import ROOT, brand_rules, load_yaml, pipeline_config
from aigc.planner import plan_by_rules


def record(row: dict) -> None:
    path = ROOT / "results" / "byteplus.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["date", "kind", "model", "size", "references", "seconds", "list_price_usd", "usage"])
        if new:
            w.writeheader()
        w.writerow(dict(date=datetime.now(timezone.utc).date().isoformat(), **row))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_yaml("configs/byteplus.yaml")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="kind", required=True)
    im = sub.add_parser("image")
    im.add_argument("brief")
    im.add_argument("--ref", type=Path, action="append", default=[], help="photo of the real product")
    im.add_argument("--model", default=cfg["defaults"]["image"])
    vi = sub.add_parser("video")
    vi.add_argument("image", type=Path, help="product image without people; see docs/BYTEPLUS.md")
    vi.add_argument("--prompt", default="Slow push-in. Steam rises from the cup. The cup does not change.")
    vi.add_argument("--model", default=cfg["defaults"]["video"])
    vi.add_argument("--seconds", type=int, default=5)
    for p in (im, vi):
        p.add_argument("--live", action="store_true", help="really call the API; this costs money")
        p.add_argument("--out", type=Path, default=ROOT / "outputs")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if a.kind == "image":
        brand = brand_rules()
        params = prompts.build(plan_by_rules(a.brief), brand, pipeline_config()["generation"])
        hits = blocklist.find_blocked(a.brief, brand["blocklist"])
        if hits:
            raise SystemExit(f"blocked: {hits}")
        price = image_cost(a.model, params.width, params.height, len(a.ref), cfg)
        if not a.live:
            g = SeedreamGenerator(client=object(), model=a.model, references=a.ref, trigger=brand["brand"]["trigger"])
            body = ArkClient.image_body(a.model, g.prompt(params), params.width, params.height, watermark=False)
            print("DRY RUN, nothing sent.", f"References: {len(a.ref)}. List price: {price} USD")
            print(json.dumps(body, indent=2, ensure_ascii=False))
            return
        g = SeedreamGenerator(model=a.model, references=a.ref, trigger=brand["brand"]["trigger"])
        path = a.out / f"seedream_{stamp}.png"
        g.generate(params).save(path)
        r = g.results[0]
        record(dict(kind="image", model=r.model, size=f"{params.width}x{params.height}", references=len(a.ref),
                    seconds=r.seconds, list_price_usd=r.cost_usd, usage=json.dumps(r.usage)))
        print(f"{path}  {r.seconds} s, list price {r.cost_usd} USD, usage {r.usage}")
    else:
        if not a.live:
            print(f"DRY RUN, nothing sent. Would send {a.image} to {a.model} for {a.seconds} s at 720p.")
            return
        import time
        t = time.perf_counter()
        c = ArkClient()
        with Image.open(a.image) as frame:
            task = c.start_video(a.model, a.prompt, first_frame=frame, seconds=a.seconds)
        print("task", task)
        video, info = c.wait_video(task)
        path = a.out / f"seedance_{stamp}.mp4"
        path.write_bytes(video)
        record(dict(kind="video", model=a.model, size=info.get("resolution"), references=1,
                    seconds=round(time.perf_counter() - t, 1), list_price_usd="", usage=json.dumps(info.get("usage"))))
        print(path, info.get("usage"))


if __name__ == "__main__":
    main()
