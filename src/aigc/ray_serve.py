"""Image generation as a Ray Serve deployment: one replica per GPU, Ray routes and restarts.

An alternative to the Redis queue + workers, measured against it in scripts/ray_bench.py. Ray Serve is a
request/response router: a request in flight on a replica that dies fails (the caller must retry), whereas the
Redis queue hands the job to another worker by itself. Install with `pip install "ray[serve]"`.
"""
from __future__ import annotations

import base64
import io

from ray import serve

from .schemas import GenParams


@serve.deployment(ray_actor_options={"num_gpus": 1}, max_ongoing_requests=1)  # one pipeline call at a time per GPU
class SdxlReplica:
    def __init__(self, kind: str = "sdxl", lora: str | None = None, fake_s: float = 0):
        self.fake_s = fake_s
        if fake_s:  # for tests without a GPU
            from .generators import MockGenerator
            self.generator = MockGenerator(delay_s=fake_s)
        else:
            from .generators import DiffusersGenerator
            self.generator = DiffusersGenerator(kind, lora=lora)

    def pid(self) -> int:
        import os
        return os.getpid()

    def generate(self, params: dict) -> str:
        image = self.generator.generate(GenParams(**params))
        buf = io.BytesIO()
        image.save(buf, "PNG")
        return base64.b64encode(buf.getvalue()).decode()


def app(replicas: int = 1, kind: str = "sdxl", lora: str | None = None, fake_s: float = 0, gpus: float = 1):
    return SdxlReplica.options(num_replicas=replicas, ray_actor_options={"num_gpus": gpus}).bind(kind, lora, fake_s)
