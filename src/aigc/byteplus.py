"""BytePlus ModelArk client: Seedream (images), Seedance (video), Seed (vision checks).

The key comes from the ARK_API_KEY environment variable. It is sent only to ModelArk, never to
the storage address a result is downloaded from, and is never put in a log or an error message.
"""
from __future__ import annotations

import base64
import io
import json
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


UNAVAILABLE = {"ModelNotOpen", "SetLimitExceeded", "InvalidEndpoint.ClosedEndpoint"}  # try the next model


def fit_size(model: str, width: int, height: int, cfg: dict | None = None) -> tuple[int, int]:
    """Smallest size with the same shape that the model accepts. Sides are multiples of 8."""
    m = (cfg or load_yaml("configs/byteplus.yaml"))["image_models"].get(model) or {}
    need = m.get("min_pixels", 0)
    if width * height >= need:
        return width, height
    scale = (need / (width * height)) ** 0.5
    w, h = (int(-(-width * scale // 8) * 8), int(-(-height * scale // 8) * 8))  # round up to a multiple of 8
    return w, h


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
                 sleep=time.sleep, prices: dict | None = None, max_usd: float | None = None):
        key = (api_key or os.environ.get("ARK_API_KEY", "")).strip()
        if not key:
            raise ArkError("NoKey", "set the ARK_API_KEY environment variable")
        self.api = httpx.Client(base_url=base_url, timeout=300, transport=transport,
                                headers={"Authorization": f"Bearer {key}"})
        self.plain = httpx.Client(timeout=120, transport=transport)  # for downloads: carries no key
        self.retries, self.sleep, self.prices = retries, sleep, prices
        cfg = prices or load_yaml("configs/byteplus.yaml")
        env = os.environ.get("AIGC_BYTEPLUS_MAX_USD")
        self.max_usd = max_usd if max_usd is not None else float(env) if env else cfg.get("max_usd_per_process")
        self.unpriced_usd = cfg.get("unpriced_usd", 0.05)
        self.video_usd = cfg.get("video_usd_per_task", 1.0)  # no video list price recorded: count it high
        self.spent_usd = 0.0  # list prices of the calls made by this client

    def _reserve(self, usd: float | None) -> float:
        """Refuse a call that would pass the spend cap. Unpriced calls count as unpriced_usd."""
        usd = self.unpriced_usd if usd is None else usd
        if self.max_usd is not None and self.spent_usd + usd > self.max_usd + 1e-9:
            raise ArkError("BudgetExceeded", f"spend cap {self.max_usd} USD reached ({self.spent_usd:.3f} spent)")
        return usd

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
        cost = image_cost(model, width, height, len(references), self.prices)
        charge = self._reserve(cost)
        t = time.perf_counter()
        data = self._call("POST", "images/generations",
                          self.image_body(model, prompt, width, height, references, watermark))
        self.spent_usd += charge  # counted once the service accepted the job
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
        return ArkImage(im, model, round(time.perf_counter() - t, 2), cost, data.get("usage") or {})

    # ---- Seedance ------------------------------------------------------------
    def start_video(self, model: str, prompt: str, first_frame=None, asset_id: str | None = None,
                    seconds: int = 5, resolution: str = "720p", ratio: str = "adaptive", watermark: bool = True) -> str:
        charge = self._reserve(self.video_usd)
        content: list[dict] = [{"type": "text", "text": prompt}]
        if asset_id or first_frame is not None:
            url = f"asset://{asset_id}" if asset_id else data_uri(first_frame)
            content.append({"type": "image_url", "image_url": {"url": url}, "role": "first_frame"})
        task = self._call("POST", "contents/generations/tasks", {
            "model": model, "content": content, "duration": seconds, "resolution": resolution, "ratio": ratio,
            "watermark": watermark, "generate_audio": False})["id"]
        self.spent_usd += charge
        return task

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
    request gives a different picture each time. If a model is not open, paused or out of quota for the
    account, the next one in `fallbacks` is tried; the size is raised to the model's minimum and the
    picture is scaled back to the size asked for, so the rest of the pipeline sees what it asked for.
    """

    def __init__(self, client: ArkClient | None = None, model: str | None = None, references=(), trigger: str = "",
                 fallbacks: list[str] | None = None):
        self.cfg = load_yaml("configs/byteplus.yaml")
        self.client = client or ArkClient()
        self.references, self.trigger = list(references), trigger
        kind = "edit" if self.references else "image"
        chain = fallbacks if fallbacks is not None else self.cfg.get("fallbacks", {}).get(kind, [])
        self.model = model or self.cfg["defaults"][kind]
        self.models = list(dict.fromkeys([self.model, *chain]))
        self.name = f"byteplus:{self.model}"
        self.results: list[ArkImage] = []
        self.skipped: dict[str, str] = {}  # model -> why it was passed over

    def prompt(self, p: GenParams) -> str:
        text = p.prompt.replace(f"{self.trigger} ", "") if self.trigger else p.prompt  # LoRA word means nothing here
        if self.references:
            text = f"Show the same cup as in image 1, keeping its shape, colour and handle. {text}"
        return f"{text}. No text, no logo, no people."

    def generate(self, p: GenParams) -> Image.Image:
        # our own invisible watermark and C2PA are added at export, so no visible label here
        last: ArkError | None = None
        for model in [m for m in self.models if m not in self.skipped] or self.models[-1:]:
            w, h = fit_size(model, p.width, p.height, self.cfg)
            try:
                result = self.client.image(model, self.prompt(p), w, h, self.references, watermark=False)
            except ArkError as exc:
                if exc.code not in UNAVAILABLE:
                    raise
                self.skipped[model], last = exc.code, exc  # do not ask this model again in this process
                continue
            if result.image.size != (p.width, p.height):
                result.image = result.image.resize((p.width, p.height), Image.LANCZOS)
            self.name = f"byteplus:{model}"
            self.results.append(result)
            return result.image
        raise last or ArkError("NoModel", "no image model is available")


class SeedanceAnimator:
    """Image to short video with Seedance. A job's task id is saved next to the output before waiting, so a
    worker that restarts picks the same task up again instead of paying for a second one."""

    def __init__(self, client: ArkClient | None = None, models: list[str] | None = None):
        cfg = load_yaml("configs/byteplus.yaml")
        self.client = client or ArkClient()
        self.models = models or list(dict.fromkeys([cfg["defaults"]["video"], *cfg.get("fallbacks", {}).get("video", [])]))

    def animate(self, first_frame: str | Path, out: str | Path, prompt: str, seconds: int = 5,
                timeout: float = 900) -> dict:
        out = Path(out)
        ticket = out.with_suffix(".task.json")
        if out.exists():
            return {"status": "done", "path": str(out)}
        if ticket.exists():  # resume: never start a second paid task for the same output
            job = json.loads(ticket.read_text(encoding="utf-8"))
        else:
            job, last = None, None
            for model in self.models:
                try:
                    with Image.open(first_frame) as frame:
                        job = {"model": model, "task": self.client.start_video(model, prompt, first_frame=frame,
                                                                                seconds=seconds, watermark=False)}
                    break
                except ArkError as exc:
                    if exc.code not in UNAVAILABLE:
                        raise
                    last = exc
            if job is None:
                raise last or ArkError("NoModel", "no video model is available")
            out.parent.mkdir(parents=True, exist_ok=True)
            ticket.write_text(json.dumps(job), encoding="utf-8")
        video, info = self.client.wait_video(job["task"], timeout=timeout)
        out.write_bytes(video)
        ticket.unlink(missing_ok=True)
        return {"status": "done", "path": str(out), "model": job["model"], "task": job["task"],
                "usage": info.get("usage")}
