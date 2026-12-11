"""Product photo -> short video with Stable Video Diffusion XT (25 frames at 7 fps = 3.6 s).

    python scripts/img2vid.py outputs/<run>.png

Motion is steered only by motion_bucket_id (higher = more); SVD takes no text prompt.
Use an EXPORTED image: the script does not check approval itself.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import export_to_video
from PIL import Image, ImageOps

MODEL = "stabilityai/stable-video-diffusion-img2vid-xt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--fps", type=int, default=7)
    ap.add_argument("--motion", type=int, default=90)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    pipe = StableVideoDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16")
    pipe.enable_model_cpu_offload()
    image = ImageOps.fit(Image.open(a.image).convert("RGB"), (1024, 576))
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    frames = pipe(image, num_frames=25, decode_chunk_size=2, fps=a.fps, motion_bucket_id=a.motion,
                  num_inference_steps=a.steps, generator=torch.Generator("cpu").manual_seed(a.seed)).frames[0]
    seconds = time.perf_counter() - t

    name = a.image.stem
    export_to_video(frames, str(a.out / f"{name}.mp4"), fps=a.fps)
    small = [f.resize((512, 288)) for f in frames]
    small[0].save(a.out / f"{name}.gif", save_all=True, append_images=small[1:], duration=1000 // a.fps, loop=0)
    info = dict(date=datetime.now(timezone.utc).date().isoformat(), model=MODEL, gpu=torch.cuda.get_device_name(0),
                frames=len(frames), fps=a.fps, video_seconds=round(len(frames) / a.fps, 2), steps=a.steps,
                motion=a.motion, seed=a.seed, generation_seconds=round(seconds, 1),
                peak_vram_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2), offload=True)
    results = Path(__file__).resolve().parents[1] / "results"
    results.mkdir(exist_ok=True)
    (results / f"video_{name}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
