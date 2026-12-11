"""Three ways to turn GenParams into an image: diffusers, ComfyUI, and a labelled mock."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw

from .comfy_client import ComfyClient, fill_workflow
from .schemas import GenParams


class Generator(Protocol):
    name: str

    def generate(self, p: GenParams) -> Image.Image: ...


class MockGenerator:
    """Draws a placeholder stamped MOCK, so the control flow can run without a GPU."""
    name = "mock"

    def __init__(self, background: str = "#C89F7B", delay_s: float = 0):
        self.background, self.delay_s = background, delay_s  # the delay stands in for GPU time

    def generate(self, p: GenParams) -> Image.Image:
        time.sleep(self.delay_s)
        img = Image.new("RGB", (p.width, p.height), self.background)
        ImageDraw.Draw(img).text((40, 40), f"MOCK - not a generated image\nseed {p.seed}", fill="#1F3A34")
        return img


class ComfyGenerator:
    def __init__(self, workflow: str | Path, url: str = "http://127.0.0.1:8188", timeout: float = 600):
        self.workflow, self.client = Path(workflow), ComfyClient(url, timeout=timeout)
        self.name = f"comfyui:{self.workflow.stem}"

    def generate(self, p: GenParams) -> Image.Image:
        return self.client.run(fill_workflow(self.workflow, p))[0]


class DiffusersGenerator:
    """kind: sdxl | sdxl-lcm | flux-schnell"""

    def __init__(self, kind: str = "sdxl", lora: str | None = None, model_id: str | None = None,
                 offload: bool | None = None, attention: str = "sdpa", compile_: bool = False,
                 dtype: str | None = None):
        import torch
        from diffusers import (
            AutoencoderKL,
            DPMSolverMultistepScheduler,
            FluxPipeline,
            LCMScheduler,
            StableDiffusionXLPipeline,
        )
        if kind not in ("sdxl", "sdxl-lcm", "flux-schnell"):
            raise ValueError(f"unknown kind '{kind}'")
        self.torch, self.kind, self.name = torch, kind, f"diffusers:{kind}"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # T4 has no native bf16, so it gets fp16; A100 and L4 get bf16.
        native_bf16 = self.device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        auto = "float32" if self.device == "cpu" else ("bfloat16" if native_bf16 else "float16")
        self.dtype = dtype or auto
        torch_dtype = getattr(torch, self.dtype)

        if kind == "flux-schnell":
            self.pipe = FluxPipeline.from_pretrained(
                model_id or "black-forest-labs/FLUX.1-schnell", torch_dtype=torch_dtype)
        else:
            extra = {}
            if model_id is None:
                extra["variant"] = "fp16"
                if self.dtype == "float16":
                    # the stock SDXL VAE overflows to black images in fp16
                    extra["vae"] = AutoencoderKL.from_pretrained(
                        "madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch_dtype)
            self.pipe = StableDiffusionXLPipeline.from_pretrained(
                model_id or "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch_dtype, **extra)
            if kind == "sdxl-lcm":
                self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)
            else:
                self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    self.pipe.scheduler.config, use_karras_sigmas=True)
        self.adapters: dict[str, float] = {}
        if kind == "sdxl-lcm" and model_id is None:
            self.pipe.load_lora_weights("latent-consistency/lcm-lora-sdxl", adapter_name="lcm")
            self.adapters["lcm"] = 1.0
        if lora:
            self.pipe.load_lora_weights(lora, adapter_name="brand")
            self.adapters["brand"] = 1.0

        if attention == "eager":  # plain attention, to measure what SDPA buys
            from diffusers.models.attention_processor import AttnProcessor
            self.pipe.unet.set_attn_processor(AttnProcessor())
        # FLUX's 12B transformer does not fit on a 16 GB card, so it is offloaded there.
        if offload is None:
            offload = (kind == "flux-schnell" and self.device == "cuda"
                       and torch.cuda.get_device_properties(0).total_memory < 30e9)
        if offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)
        if compile_:
            part = "transformer" if kind == "flux-schnell" else "unet"
            getattr(self.pipe, part).compile()

    def generate_batch(self, p: GenParams, n: int = 1) -> list[Image.Image]:
        if self.adapters:
            if "brand" in self.adapters:
                self.adapters["brand"] = p.lora_scale
            self.pipe.set_adapters(list(self.adapters), list(self.adapters.values()))
        # CPU generators: the same seed gives the same start noise on any GPU
        gens = [self.torch.Generator("cpu").manual_seed(p.seed + i) for i in range(n)]
        kw = dict(prompt=p.prompt, width=p.width, height=p.height, num_inference_steps=p.steps,
                  num_images_per_prompt=n, generator=gens)
        if self.kind == "flux-schnell":  # distilled: no CFG and no negative prompt
            kw |= dict(guidance_scale=0.0, max_sequence_length=256)
        else:
            kw |= dict(guidance_scale=p.cfg, negative_prompt=p.negative)
        return self.pipe(**kw).images

    def generate(self, p: GenParams) -> Image.Image:
        return self.generate_batch(p, 1)[0]
