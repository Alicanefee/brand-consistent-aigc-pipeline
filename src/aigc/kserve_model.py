"""The image generator as a KServe predictor (V1 protocol).

    AIGC_BACKEND=mock python -m aigc.kserve_model          # serves on :8080
    curl -X POST localhost:8080/v1/models/aigc-sdxl:predict -d '{"instances": [{"prompt": "a cup", "seed": 1}]}'

Each instance is a GenParams (prompt, seed, steps, ...); each prediction is a base64 PNG. Only the generating
step is served here: checking, approval and export stay in the pipeline API. Deployed by deploy/kserve.
AIGC_BACKEND: mock (no GPU) or diffusers; AIGC_KIND: sdxl | sdxl-lcm; AIGC_LORA: optional LoRA file.
"""
from __future__ import annotations

import base64
import io
import os

import kserve

from .schemas import GenParams


class AigcGenerator(kserve.Model):
    def __init__(self, name: str = "aigc-sdxl"):
        super().__init__(name)
        self.generator = None
        self.load()

    def load(self) -> bool:
        backend = os.environ.get("AIGC_BACKEND", "mock")
        if backend == "mock":
            from .generators import MockGenerator
            self.generator = MockGenerator(delay_s=float(os.environ.get("AIGC_MOCK_DELAY_S", "0")))
        elif backend == "diffusers":
            from .generators import DiffusersGenerator
            self.generator = DiffusersGenerator(os.environ.get("AIGC_KIND", "sdxl"),
                                                lora=os.environ.get("AIGC_LORA") or None)
        else:
            raise RuntimeError(f"AIGC_BACKEND must be mock or diffusers, not '{backend}'")
        self.ready = True
        return self.ready

    def predict(self, payload: dict, headers: dict | None = None) -> dict:
        predictions = []
        for instance in payload["instances"]:
            p = GenParams(**instance)
            buf = io.BytesIO()
            self.generator.generate(p).save(buf, "PNG")
            predictions.append({"seed": p.seed, "generator": self.generator.name,
                                "image_png_b64": base64.b64encode(buf.getvalue()).decode()})
        return {"predictions": predictions}


if __name__ == "__main__":
    kserve.ModelServer().start([AigcGenerator(os.environ.get("AIGC_MODEL_NAME", "aigc-sdxl"))])
