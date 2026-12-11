"""Writes workflows/*.json (ComfyUI API format). Edit here, then run it again."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "workflows"


def node(cls, title, **inputs):
    return {"class_type": cls, "_meta": {"title": title}, "inputs": inputs}


def graph(ckpt, *, loras=(), sampler, latent="EmptyLatentImage"):
    wf = {"1": node("CheckpointLoaderSimple", "checkpoint", ckpt_name=ckpt)}
    model, clip = ["1", 0], ["1", 1]
    for i, (title, file, strength) in enumerate(loras):
        key = str(10 + i)
        wf[key] = node("LoraLoader", title, lora_name=file, strength_model=strength,
                       strength_clip=strength, model=model, clip=clip)
        model, clip = [key, 0], [key, 1]
    wf["2"] = node("CLIPTextEncode", "positive", text="", clip=clip)
    wf["3"] = node("CLIPTextEncode", "negative", text="", clip=clip)
    wf["4"] = node(latent, "latent", width=1024, height=1024, batch_size=1)
    title, settings = sampler
    wf["5"] = node("KSampler", title, seed=0, denoise=1.0, model=model, positive=["2", 0],
                   negative=["3", 0], latent_image=["4", 0], **settings)
    wf["6"] = node("VAEDecode", "decode", samples=["5", 0], vae=["1", 2])
    wf["7"] = node("SaveImage", "save", filename_prefix="aigc", images=["6", 0])
    return wf


SDXL = "sd_xl_base_1.0.safetensors"
FULL = ("sampler", dict(steps=30, cfg=6.5, sampler_name="dpmpp_2m", scheduler="karras"))
BRAND = ("brand_lora", "kumrel_lora.safetensors", 0.8)
# 'sampler_fixed': few-step models break if the pipeline sends 30 steps and CFG 6.5
LCM = ("sampler_fixed", dict(steps=8, cfg=1.5, sampler_name="lcm", scheduler="sgm_uniform"))
FLUX = ("sampler_fixed", dict(steps=4, cfg=1.0, sampler_name="euler", scheduler="simple"))

for name, wf in {
    "sdxl_base": graph(SDXL, sampler=FULL),
    "sdxl_lora": graph(SDXL, loras=[BRAND], sampler=FULL),
    "sdxl_lora_lcm": graph(SDXL, loras=[("lcm_lora", "lcm-lora-sdxl.safetensors", 1.0), BRAND], sampler=LCM),
    "flux_schnell": graph("flux1-schnell-fp8.safetensors", sampler=FLUX, latent="EmptySD3LatentImage"),
}.items():
    (OUT / f"{name}.json").write_text(json.dumps(wf, indent=2) + "\n", encoding="utf-8")
