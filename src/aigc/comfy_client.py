"""Small ComfyUI API client (HTTP + WebSocket)."""
from __future__ import annotations

import io
import json
import time
import uuid
from pathlib import Path

import httpx
from PIL import Image

from .schemas import GenParams


class ComfyError(RuntimeError):
    pass


def fill_workflow(path: str | Path, p: GenParams) -> dict:
    """Set parameters by node TITLE, so renumbering nodes in the UI does not break this."""
    wf = json.loads(Path(path).read_text(encoding="utf-8"))
    by_title = {n["_meta"]["title"]: n["inputs"] for n in wf.values()}

    def put(title: str, required: bool = True, **values):
        if title not in by_title:
            if required:
                raise ComfyError(f"workflow has no node titled '{title}'")
            return
        unknown = set(values) - set(by_title[title])
        if unknown:
            raise ComfyError(f"node '{title}' has no inputs {sorted(unknown)}")
        by_title[title].update(values)

    put("positive", text=p.prompt)
    put("negative", required=False, text=p.negative)
    put("latent", width=p.width, height=p.height)
    if "sampler" in by_title:
        put("sampler", seed=p.seed, steps=p.steps, cfg=p.cfg, sampler_name=p.sampler, scheduler=p.scheduler)
    else:  # few-step workflows fix their own steps and CFG in the JSON
        put("sampler_fixed", seed=p.seed)
    put("brand_lora", required=False, strength_model=p.lora_scale, strength_clip=p.lora_scale)
    return wf


class ComfyClient:
    def __init__(self, url: str = "http://127.0.0.1:8188", timeout: float = 600, transport=None):
        self.url, self.timeout, self.client_id = url.rstrip("/"), timeout, uuid.uuid4().hex
        self.http = httpx.Client(base_url=self.url, timeout=60, transport=transport)

    def submit(self, workflow: dict) -> str:
        r = self.http.post("/prompt", json={"prompt": workflow, "client_id": self.client_id})
        if r.status_code != 200:
            raise ComfyError(f"ComfyUI refused the workflow ({r.status_code}): {r.text[:800]}")
        return r.json()["prompt_id"]

    def wait(self, prompt_id: str, poll: float = 0.5) -> dict:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            r = self.http.get(f"/history/{prompt_id}")
            r.raise_for_status()
            entry = r.json().get(prompt_id)
            if entry:
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    detail = [m[1] for m in status.get("messages", []) if m[0] == "execution_error"]
                    raise ComfyError(f"ComfyUI failed: {json.dumps(detail)[:800]}")
                if status.get("completed", True):
                    return entry
            time.sleep(poll)
        raise ComfyError(f"no result after {self.timeout} s")

    def progress(self, workflow: dict):
        """Submit and yield (event, data) live over a WebSocket; the last is ('prompt_id', {...})."""
        import websocket  # from the websocket-client package
        ws = websocket.create_connection(
            self.url.replace("http", "ws", 1) + f"/ws?clientId={self.client_id}", timeout=self.timeout)
        try:
            pid = self.submit(workflow)
            while True:
                msg = ws.recv()
                if not isinstance(msg, str):
                    continue  # binary preview frame
                event = json.loads(msg)
                data = event.get("data", {})
                if data.get("prompt_id") not in (None, pid):
                    continue
                yield event["type"], data
                if event["type"] == "execution_error":
                    raise ComfyError(json.dumps(data)[:800])
                if event["type"] == "executing" and data.get("node") is None:
                    break
            yield "prompt_id", {"prompt_id": pid}
        finally:
            ws.close()

    def images(self, entry: dict) -> list[Image.Image]:
        out = []
        for node in entry.get("outputs", {}).values():
            for ref in node.get("images", []):
                if ref.get("type") != "output":
                    continue
                r = self.http.get("/view", params={k: ref[k] for k in ("filename", "subfolder", "type")})
                r.raise_for_status()
                out.append(Image.open(io.BytesIO(r.content)).convert("RGB"))
        if not out:
            raise ComfyError("workflow finished without an image")
        return out

    def run(self, workflow: dict) -> list[Image.Image]:
        return self.images(self.wait(self.submit(workflow)))
