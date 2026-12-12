from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def brand_rules() -> dict:
    """configs/brand_rules.yaml, or the file in AIGC_BRAND_RULES (a real brand's rules kept out of the repo)."""
    return load_yaml(os.environ.get("AIGC_BRAND_RULES") or "configs/brand_rules.yaml")


def pipeline_config() -> dict:
    return load_yaml("configs/pipeline.yaml")
