"""Prompt chain: spec -> prompt -> revised prompt after a failed check."""
from __future__ import annotations

from .schemas import CreativeSpec, GenParams

# SDXL's CLIP encoders cut off at 77 tokens, so text past that is silently ignored.
MAX_WORDS = 52
SIZES = {"1:1": (1024, 1024), "4:5": (896, 1152), "16:9": (1344, 768)}  # SDXL training sizes

# failed check -> (added to the prompt, added to the negative prompt)
FIXES = {
    "product_visible": ("single cup centered in frame", "empty table"),
    "logo_area_clear": ("plain unmarked cup surface", "emblem, sticker"),
    "no_unwanted_text": ("plain unmarked surfaces", "typography, lettering, signage"),
    "no_deformation": ("one well formed cup with one handle", "warped, melted"),
    "style_match": ("soft daylight product photo", "cartoon, illustration, 3d render"),
    "palette": ("earthy brown and cream tones", "neon colors, purple, bright blue"),
    "clip_score": ("", ""),  # retry with a new seed only
    "nsfw": ("product only still life", "skin"),
}


def _join(parts: list[str]) -> str:
    items = [p for part in parts if part for p in part.split(", ")]
    return ", ".join(dict.fromkeys(items))  # drops duplicates, keeps order


def build(spec: CreativeSpec, brand: dict, gen: dict, fixes: list[str] | None = None,
          seed_offset: int = 0) -> GenParams:
    fixes = [f for f in fixes or [] if f in FIXES]
    b, style = brand["brand"], brand["style"]
    season = "" if spec.season == "none" else f"{spec.season} atmosphere"
    # Fixes come right after the subject so they survive truncation.
    prompt = _join([f"photo of {b['trigger']} {b['product']} {spec.scene}",
                    *[FIXES[f][0] for f in fixes], spec.mood, season, style["positive"]])
    words = prompt.split()
    if len(words) > MAX_WORDS:
        prompt = " ".join(words[:MAX_WORDS]).rstrip(",")
    width, height = SIZES[spec.aspect]
    return GenParams(prompt=prompt,
                     negative=_join([*[FIXES[f][1] for f in fixes], style["negative"]]),
                     width=width, height=height, seed=gen["seed"] + seed_offset,
                     **{k: gen[k] for k in ("steps", "cfg", "sampler", "scheduler", "lora_scale")})
