from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def brand_rules() -> dict:
    return load_yaml("configs/brand_rules.yaml")


def pipeline_config() -> dict:
    return load_yaml("configs/pipeline.yaml")
