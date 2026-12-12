"""The checking model two ways: in-process transformers (4-bit, as the pipeline runs it) and a vLLM server.

    vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8021 --max-model-len 8192 --limit-mm-per-prompt '{"image": 1}'
    python scripts/vlm_bench.py --images outputs/bench --way transformers --out results/vllm/transformers.json
    python scripts/vlm_bench.py --images outputs/bench --way transformers-bf16 --out results/vllm/transformers_bf16.json
    python scripts/vlm_bench.py --images outputs/bench --way vllm --concurrency 1 4 8 --out results/vllm/vllm.json

Each image gets the pipeline's own checklist question (vlm_qa.observe). Reported per image: seconds, and the
yes/no answers, so the two ways can be compared for agreement as well as speed.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aigc.config import brand_rules  # noqa: E402
from aigc.vlm_qa import observe  # noqa: E402

FLAGS = ["product_visible", "logo_area_clear", "no_unwanted_text", "no_deformation", "style_match"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--way", choices=["transformers", "transformers-bf16", "vllm"], required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8021")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    paths = sorted(p for p in Path(a.images).glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    images = [Image.open(p).convert("RGB") for p in paths]
    brand = brand_rules()
    t = time.perf_counter()
    if a.way == "vllm":
        from aigc.models_gpu import VllmInspector
        insp = VllmInspector(url=a.url)
    else:
        from aigc.models_gpu import QwenInspector
        insp = QwenInspector(four_bit=a.way == "transformers")  # 4-bit is how the pipeline runs it
    load_s = round(time.perf_counter() - t, 1)

    def one(i: int) -> dict:
        t0 = time.perf_counter()
        try:
            obs = observe(insp, images[i], brand)
            return dict(image=paths[i].name, s=round(time.perf_counter() - t0, 2),
                        **{k: getattr(obs, k) for k in FLAGS})
        except Exception as exc:
            return dict(image=paths[i].name, s=round(time.perf_counter() - t0, 2), error=str(exc)[:200])

    one(0)  # warm-up
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    runs = []
    for c in a.concurrency:
        t = time.perf_counter()
        with ThreadPoolExecutor(c) as pool:
            rows = list(pool.map(one, range(len(images))))
        wall = time.perf_counter() - t
        ok = [r for r in rows if "error" not in r]
        runs.append(dict(concurrency=c, images=len(rows), failed=len(rows) - len(ok), wall_s=round(wall, 1),
                         images_per_min=round(60 * len(rows) / wall, 2),
                         median_s_per_request=round(statistics.median(r["s"] for r in rows), 2), answers=rows))
        print(f"{a.way} concurrency {c}: {runs[-1]['images_per_min']} images/min, {len(ok)}/{len(rows)} ok", flush=True)
    result = dict(way=a.way, model="Qwen/Qwen2.5-VL-7B-Instruct", load_s=load_s,
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", runs=runs)
    if a.way != "vllm" and torch.cuda.is_available():
        result["peak_vram_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    result["precision"] = "bitsandbytes nf4" if a.way == "transformers" else "bfloat16"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
