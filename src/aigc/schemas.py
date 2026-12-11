"""Typed data passed between pipeline steps."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CreativeSpec(BaseModel):
    """What the Turkish brief asks for, in English, ready for prompting."""
    model_config = ConfigDict(extra="forbid")
    scene: str = Field(max_length=120)
    mood: str = Field(max_length=60)
    season: Literal["spring", "summer", "autumn", "winter", "none"] = "none"
    aspect: Literal["1:1", "4:5", "16:9"] = "1:1"
    overlay_text: str = Field(default="", max_length=80)


class GenParams(BaseModel):
    """Everything needed to reproduce one image."""
    prompt: str
    negative: str = ""
    width: int = 1024
    height: int = 1024
    steps: int = 30
    cfg: float = 6.5
    sampler: str = "dpmpp_2m"
    scheduler: str = "karras"
    seed: int = 0
    lora_scale: float = 0.8


class VLMObservation(BaseModel):
    """Yes/no answers from the VLM. Booleans, because VLM 0-100 scores are poorly calibrated."""
    model_config = ConfigDict(extra="forbid", strict=True)
    product_visible: bool
    logo_area_clear: bool
    no_unwanted_text: bool
    no_deformation: bool
    style_match: bool
    caption_tr: str
    caption_en: str
    tags: list[str]


class QAReport(BaseModel):
    image: str
    decision: Literal["accept", "reject"]
    reasons: list[str]
    brand_score: float | None = None
    clip_score: float | None = None
    nsfw_score: float | None = None
    palette_coverage: float | None = None
    reference_similarity: float | None = None
    observation: VLMObservation | None = None
    backend: str
