"""BytePlus ModelArk client: Seedream (images), Seedance (video), Seed (vision checks).

The key comes from the ARK_API_KEY environment variable. It is sent only to ModelArk, never to
the storage address a result is downloaded from, and is never put in a log or an error message.
"""
from __future__ import annotations

import base64
import io
import os
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from PIL import Image, ImageOps

from .config import load_yaml
from .schemas import GenParams

BASE_URL = "https://ark.ap-southeast.bytepluses.com/api/v3"
MAX_SIDE = 2048  # references are shrunk to this before upload


class ArkError(RuntimeError):
    def __init__(self, code: str, message: str, status: int = 0):
        super().__init__(f"{code}: {message}"[:400])
        self.code, self.status = code, status


@dataclass
class ArkImage:
    image: Image.Image
    model: str
    seconds: float
    cost_usd: float | None
    usage: dict


def data_uri(source: str | Path | Image.Image) -> str:
    """Re-encode as JPEG: shrinks the upload and drops EXIF, including GPS position."""
    if not isinstance(source, Image.Image):
        source = Image.open(source)
    im = ImageOps.exif_transpose(source).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def image_cost(model: str, width: int, height: int, references: int = 0, cfg: dict | None = None) -> float | None:
    """List price in USD, or None if the model is not in configs/byteplus.yaml."""
    m = (cfg or load_yaml("configs/byteplus.yaml"))["image_models"].get(model)
    if m is None:
        return None
    for tier in m["output"]:
        if width * height <= tier["max_pixels"]:
            paid = max(0, references - m.get("free_references", 0))
            return round(tier["usd"] + paid * m.get("usd_per_reference", 0), 4)
    return None


class ArkClient:
    def __init__(self, api_key: str | None = None, base_url: str = BASE_URL, transport=None, retries: int = 3,
                 sleep=time.sleep, prices: dict | None = None):
        key = (api_key or os.environ.get("ARK_API_KEY", "")).strip()
        if not key:
            raise ArkError("NoKey", "set the ARK_API_KEY environment variable")
        self.api = httpx.Client(base_url=base_url, timeout=300, transport=transport,
                                headers={"Authorization": f"Bearer {key}"})
        self.plain = httpx.Client(timeout=120, transport=transport)  # for downloads: carries no key
        self.retries, self.sleep, self.prices = retries, sleep, prices

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        for attempt in range(self.retries + 1):
            # A timeout is NOT retried: the job may have run, and a second call could be billed again.
            r = self.api.request(method, path.lstrip("/"), json=body)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                self.sleep(2 ** attempt)
                continue
            break
        try:
            data = r.json()
        except ValueError:
            data = {}
        if r.status_code >= 400 or data.get("error"):
            e = data.get("error") or {}
            raise ArkError(e.get("code") or f"HTTP{r.status_code}", e.get("message") or "no details", r.status_code)
        return data

    def _download(self, url: str) -> bytes:
        if not url.startswith("https://"):
            raise ArkError("BadUrl", "result address is not https")
        r = self.plain.get(url)  # result links expire after 24 hours, so fetch at once
        r.raise_for_status()
        return r.content

    # ---- Seedream ------------------------------------------------------------
    @staticmethod
    def image_body(model: str, prompt: str, width: int, height: int, references=(), watermark: bool = True) -> dict:
        body = {"model": model, "prompt": prompt, "size": f"{width}x{height}", "response_format": "b64_json",
                "watermark": watermark}
        uris = [data_uri(r) for r in references]
        if uris:
            body["image"] = uris[0] if len(uris) == 1 else uris  # the prompt calls them "image 1", "image 2"...
        return body

    def image(self, model: str, prompt: str, width: int, height: int, references=(), watermark: bool = True) -> ArkImage:
        references = list(references)
        t = time.perf_counter()
        data = self._call("POST", "images/generations",
                          self.image_body(model, prompt, width, height, references, watermark))
        item = (data.get("data") or [{}])[0]
        if item.get("error"):
            raise ArkError(item["error"].get("code", "ImageError"), item["error"].get("message", ""))
        if item.get("b64_json"):
            raw = base64.b64decode(item["b64_json"])
        elif item.get("url"):
            raw = self._download(item["url"])
        else:
            raise ArkError("NoImage", "the answer holds no image")
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        return ArkImage(im, model, round(time.perf_counter() - t, 2),
                        image_cost(model, width, height, len(references), self.prices), data.get("usage") or {})

    # ---- Seedance ------------------------------------------------------------
    def start_video(self, model: str, prompt: str, first_frame=None, asset_id: str | None = None,
                    seconds: int = 5, resolution: str = "720p", ratio: str = "adaptive", watermark: bool = True) -> str:
        content: list[dict] = [{"type": "text", "text": prompt}]
        if asset_id or first_frame is not None:
            url = f"asset://{asset_id}" if asset_id else data_uri(first_frame)
            content.append({"type": "image_url", "image_url": {"url": url}, "role": "first_frame"})
        return self._call("POST", "contents/generations/tasks", {
            "model": model, "content": content, "duration": seconds, "resolution": resolution, "ratio": ratio,
            "watermark": watermark, "generate_audio": False})["id"]

    def wait_video(self, task_id: str, timeout: float = 900, poll: float = 5) -> tuple[bytes, dict]:
        waited = 0.0
        while waited <= timeout:
            task = self._call_task(task_id)
            if task["status"] == "succeeded":
                return self._download(task["content"]["video_url"]), task
            if task["status"] in ("failed", "expired", "cancelled"):
                e = task.get("error") or {}
                raise ArkError(e.get("code") or task["status"], e.get("message") or "video task ended")
            self.sleep(poll)
            waited += poll
        raise ArkError("Timeout", f"task {task_id} is still running; fetch it again later instead of starting a new one")

    def _call_task(self, task_id: str) -> dict:
        try:
            return self._call("GET", f"contents/generations/tasks/{task_id}")
        except ArkError as exc:
            if exc.status == 200:  # a failed task carries its own "error" object; that is an answer
                return {"status": "failed", "error": {"code": exc.code, "message": str(exc)}}
            raise

    # ---- Seed (vision) -------------------------------------------------------
    def ask(self, model: str, question: str, images=(), thinking: bool | None = None) -> str:
        """thinking=False turns the model's reasoning off: on the checklist that took the answer from ~18 s to
        about 3 s, at a small cost in accuracy (results/byteplus). None leaves the model's default."""
        content = [{"type": "input_image", "image_url": data_uri(im)} for im in images]
        content.append({"type": "input_text", "text": question})
        body = {"model": model, "stream": False, "input": [{"role": "user", "content": content}]}
        if thinking is not None:
            body["thinking"] = {"type": "enabled" if thinking else "disabled"}
        data = self._call("POST", "responses", body)
        text = "".join(c.get("text", "") for o in data.get("output", []) if o.get("type") == "message"
                       for c in o.get("content", []) if c.get("type") == "output_text")
        if not text:
            raise ArkError("NoText", "the answer holds no text")
        return text


class SeedreamGenerator:
    """Drop-in generator for the orchestrator. Brand consistency comes from reference photos, not a LoRA.

    Seedream takes no seed, CFG, steps or negative prompt, so those settings do not apply: the same
    request gives a different picture each time.
    """

    def __init__(self, client: ArkClient | None = None, model: str | None = None, references=(), trigger: str = ""):
        cfg = load_yaml("configs/byteplus.yaml")
        self.client = client or ArkClient()
        self.model = model or cfg["defaults"]["image"]
        self.references, self.trigger = list(references), trigger
        self.name = f"byteplus:{self.model}"
        self.results: list[ArkImage] = []

    def prompt(self, p: GenParams) -> str:
        text = p.prompt.replace(f"{self.trigger} ", "") if self.trigger else p.prompt  # LoRA word means nothing here
        if self.references:
            text = f"Show the same cup as in image 1, keeping its shape, colour and handle. {text}"
        return f"{text}. No text, no logo, no people."

    def generate(self, p: GenParams) -> Image.Image:
        # our own invisible watermark and C2PA are added at export, so no visible label here
        result = self.client.image(self.model, self.prompt(p), p.width, p.height, self.references, watermark=False)
        self.results.append(result)
        return result.image
