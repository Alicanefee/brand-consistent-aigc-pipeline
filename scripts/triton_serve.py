"""SDXL behind NVIDIA Triton Inference Server (through PyTriton), with dynamic batching.

    python scripts/triton_serve.py serve --kind sdxl-lcm --steps 4            # HTTP on :8010, gRPC on :8011
    python scripts/triton_serve.py bench --concurrency 1 2 --requests 8 --out results/triton/triton.json

Triton gathers requests that arrive together into one batch (max_batch_size); the bench measures what that is
worth against one request at a time, and the overhead of going through the server at all. `pip install nvidia-pytriton`.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
PROMPT = "photo of a matte ceramic coffee cup on a wooden table, warm natural light"


def serve(a) -> None:
    from pytriton.decorators import batch
    from pytriton.model_config import DynamicBatcher, ModelConfig, Tensor
    from pytriton.triton import Triton, TritonConfig

    from aigc.generators import DiffusersGenerator
    from aigc.schemas import GenParams
    g = DiffusersGenerator(a.kind)
    cfg = 1.5 if a.kind == "sdxl-lcm" else 6.5

    @batch
    def infer(prompt: np.ndarray, seed: np.ndarray):
        prompts = [p[0].decode() for p in prompt]
        if len(set(prompts)) == 1:  # one pipeline call for the whole batch
            p = GenParams(prompt=prompts[0], negative="text, logo, blurry", steps=a.steps, cfg=cfg,
                          seed=int(seed[0][0]), width=a.size, height=a.size)
            images = g.generate_batch(p, len(prompts))
        else:
            images = [g.generate(GenParams(prompt=t, steps=a.steps, cfg=cfg, seed=int(s[0]), width=a.size,
                                           height=a.size)) for t, s in zip(prompts, seed)]
        return {"image": np.stack([np.asarray(im, dtype=np.uint8) for im in images])}

    with Triton(config=TritonConfig(http_port=8010, grpc_port=8011, metrics_port=8012)) as triton:
        triton.bind(model_name="sdxl", infer_func=infer,
                    inputs=[Tensor(name="prompt", dtype=bytes, shape=(1,)), Tensor(name="seed", dtype=np.int64, shape=(1,))],
                    outputs=[Tensor(name="image", dtype=np.uint8, shape=(-1, -1, 3))],
                    config=ModelConfig(max_batch_size=a.max_batch,
                                       batcher=DynamicBatcher(max_queue_delay_microseconds=a.delay_us)))
        print("triton ready", flush=True)
        triton.serve()


def bench(a) -> None:
    from pytriton.client import ModelClient

    def one(i: int) -> float:
        with ModelClient("http://127.0.0.1:8010", "sdxl", init_timeout_s=1800, inference_timeout_s=1800) as c:
            t = time.perf_counter()
            out = c.infer_sample(prompt=np.array([PROMPT.encode()]), seed=np.array([i], dtype=np.int64))
            assert out["image"].ndim == 3
            return time.perf_counter() - t

    one(0)  # warm-up
    runs = []
    for c in a.concurrency:
        t = time.perf_counter()
        with ThreadPoolExecutor(c) as pool:
            lat = list(pool.map(one, range(a.requests)))
        wall = time.perf_counter() - t
        runs.append(dict(concurrency=c, requests=a.requests, wall_s=round(wall, 1),
                         s_per_image=round(wall / a.requests, 2), median_latency_s=round(statistics.median(lat), 2)))
        print(json.dumps(runs[-1]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(date=time.strftime("%Y-%m-%d"), runs=runs, **vars(a) | {"func": None}),
                                      indent=2, default=str), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--kind", default="sdxl-lcm")
    s.add_argument("--steps", type=int, default=4)
    s.add_argument("--size", type=int, default=1024)
    s.add_argument("--max-batch", type=int, default=2)
    s.add_argument("--delay-us", type=int, default=200_000)
    s.set_defaults(func=serve)
    b = sub.add_parser("bench")
    b.add_argument("--concurrency", type=int, nargs="+", default=[1, 2])
    b.add_argument("--requests", type=int, default=8)
    b.add_argument("--out", required=True)
    b.set_defaults(func=bench)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
