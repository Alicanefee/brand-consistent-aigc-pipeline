"""Measure seconds per image and peak VRAM. Appends raw rows to results/benchmark.csv.

    python scripts/benchmark.py --group sdxl          # also: lcm, flux, all
    python scripts/benchmark.py --list

Each case runs in its own process, so one case's memory or crash cannot affect another.
Out-of-memory and crashes are recorded as results too: "does not fit" is a finding.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "benchmark.csv"
FIELDS = ["date", "gpu", "gpu_gb", "label", "kind", "dtype", "attention", "compiled", "offload", "size", "steps",
          "batch", "seed", "runs", "s_per_image_median", "s_per_image_min", "s_per_image_max", "peak_vram_gb",
          "load_s", "first_call_s", "status", "torch", "diffusers"]
BASE = dict(kind="sdxl", steps=30, cfg=6.5, size=1024, batch=1)


def cases() -> dict[str, list[dict]]:
    return {
        "sdxl": [
            dict(BASE, label="SDXL baseline"),
            dict(BASE, label="SDXL 768px", size=768),
            dict(BASE, label="SDXL 8 steps", steps=8),
            dict(BASE, label="SDXL batch 4", batch=4),
            dict(BASE, label="SDXL without SDPA", attention="eager"),
            dict(BASE, label="SDXL torch.compile", compile_=True),
        ],
        "lcm": [
            dict(BASE, label="SDXL + LCM, 4 steps", kind="sdxl-lcm", steps=4, cfg=1.5),
            dict(BASE, label="SDXL + LCM, 8 steps", kind="sdxl-lcm", steps=8, cfg=1.5),
            dict(BASE, label="SDXL + LCM, 4 steps, batch 4", kind="sdxl-lcm", steps=4, cfg=1.5, batch=4),
        ],
        "trt": [  # float16 on both sides, so only the compiler differs
            dict(BASE, label="SDXL float16", dtype="float16"),
            dict(BASE, label="SDXL float16, TensorRT UNet", dtype="float16", trt=True),
            dict(BASE, label="SDXL + LCM, 4 steps, float16", kind="sdxl-lcm", steps=4, cfg=1.5, dtype="float16"),
            dict(BASE, label="SDXL + LCM, 4 steps, float16, TensorRT UNet", kind="sdxl-lcm", steps=4, cfg=1.5,
                 dtype="float16", trt=True),
        ],
        "flux": [
            dict(BASE, label="FLUX.1-schnell, 4 steps", kind="flux-schnell", steps=4, cfg=0.0),
            dict(BASE, label="FLUX.1-schnell, 4 steps, 768px", kind="flux-schnell", steps=4, cfg=0.0, size=768),
        ],
    }


def run_one(case: dict, runs: int, seed: int, save: Path | None) -> dict:
    """Runs inside the child process."""
    import diffusers
    import torch

    from aigc.generators import DiffusersGenerator
    from aigc.schemas import GenParams
    cuda = torch.cuda.is_available()

    def sync():
        if cuda:
            torch.cuda.synchronize()

    row = dict(status="ok", torch=torch.__version__, diffusers=diffusers.__version__,
               gpu=torch.cuda.get_device_name(0) if cuda else "CPU",
               gpu_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if cuda else "")
    try:
        t = time.perf_counter()
        g = DiffusersGenerator(case["kind"], model_id=case.get("model_id"), attention=case.get("attention", "sdpa"),
                               compile_=case.get("compile_", False), dtype=case.get("dtype"))
        if case.get("trt"):  # UNet compiled to a TensorRT engine by Torch-TensorRT, on the first call
            import torch_tensorrt  # noqa: F401  (registers the backend)
            if g.adapters:  # a compiled UNet cannot switch LoRA adapters: bake them into the weights first
                g.pipe.fuse_lora(adapter_names=list(g.adapters), lora_scale=1.0)
                g.pipe.unload_lora_weights()
                g.adapters = {}
            g.pipe.unet = torch.compile(g.pipe.unet, backend="torch_tensorrt", dynamic=False,
                                        options={"enabled_precisions": {torch.float16}, "truncate_double": True,
                                                 "min_block_size": 1})
        sync()
        row |= dict(load_s=round(time.perf_counter() - t, 1), dtype=g.dtype,
                    offload=hasattr(g.pipe, "_all_hooks") and bool(g.pipe._all_hooks))
        p = GenParams(prompt="photo of a matte ceramic coffee cup on a wooden table, warm natural light",
                      negative="text, logo, blurry", width=case["size"], height=case["size"],
                      steps=case["steps"], cfg=case["cfg"], seed=seed)
        t = time.perf_counter()
        g.generate_batch(p, case["batch"])  # warm-up (and compilation): reported, not averaged in
        sync()
        row["first_call_s"] = round(time.perf_counter() - t, 2)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(runs):
            t = time.perf_counter()
            images = g.generate_batch(p.model_copy(update={"seed": seed + 100 * i}), case["batch"])
            sync()
            times.append((time.perf_counter() - t) / case["batch"])
        row |= dict(s_per_image_median=round(statistics.median(times), 3), s_per_image_min=round(min(times), 3),
                    s_per_image_max=round(max(times), 3))
        if cuda:
            row["peak_vram_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        if save:
            save.mkdir(parents=True, exist_ok=True)
            safe = "".join(c if c.isalnum() else "_" for c in case["label"])
            images[0].save(save / f"{safe}.png")
    except torch.cuda.OutOfMemoryError:
        row["status"] = "out of GPU memory"
    except Exception as exc:
        row["status"] = " ".join(f"error: {type(exc).__name__}: {exc}".split()).replace("|", "/")[:200]
    return row


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="all", choices=["all", *cases()])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--csv", type=Path, default=CSV)
    ap.add_argument("--save-images", type=Path)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--case", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.case:  # child process
        print("RESULT " + json.dumps(run_one(json.loads(a.case), a.runs, a.seed, a.save_images)))
        return
    todo = [c for name, group in cases().items() if a.group in ("all", name) for c in group]
    if a.list:
        print("\n".join(c["label"] for c in todo))
        return
    for c in todo:
        print(f"... {c['label']}", flush=True)
        cmd = [sys.executable, __file__, "--case", json.dumps(c), "--runs", str(a.runs), "--seed", str(a.seed)]
        if a.save_images:
            cmd += ["--save-images", str(a.save_images)]
        done = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        found = [line[7:] for line in done.stdout.splitlines() if line.startswith("RESULT ")]
        # -9 means the system killed it, almost always for running out of ordinary RAM
        result = json.loads(found[-1]) if found else {
            "status": f"process died (exit {done.returncode}{', probably out of RAM' if done.returncode == -9 else ''})"}
        row = dict(date=datetime.now(timezone.utc).date().isoformat(), label=c["label"], kind=c["kind"],
                   attention=c.get("attention", "sdpa"), compiled="tensorrt" if c.get("trt") else c.get("compile_", False), size=c["size"],
                   steps=c["steps"], batch=c["batch"], seed=a.seed, runs=a.runs, **result)
        if "gpu" not in row:
            import torch
            row["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        new = not a.csv.exists()
        with a.csv.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        print("   ", row["status"], row.get("s_per_image_median", ""), "s/image", row.get("peak_vram_gb", ""), "GB")


if __name__ == "__main__":
    main()
