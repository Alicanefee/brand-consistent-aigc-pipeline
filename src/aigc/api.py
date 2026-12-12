"""HTTP API.

    AIGC_BACKEND=mock       no GPU; placeholder images, checks always pass
    AIGC_BACKEND=diffusers  real models on this machine's GPU; AIGC_LORA=path to a LoRA file
    AIGC_BACKEND=comfy      real models; ComfyUI must be running at COMFY_URL
    AIGC_BACKEND=byteplus   BytePlus ModelArk; needs ARK_API_KEY; costs money
    VLLM_URL=http://...     with diffusers/comfy: the checker runs in a vLLM server instead of in-process
    AIGC_BACKEND=none       no models: workers do the generating (needs REDIS_URL)

    AIGC_API_KEYS           see auth.py. Without it there is no login: localhost only
    REDIS_URL               turns on the job queue
    uvicorn aigc.api:app --port 8000
"""
from __future__ import annotations

import logging
import os
import re
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import logs
from .audit import AuditError
from .auth import Caller, KeyRing
from .config import ROOT
from .orchestrator import IllegalTransition, Orchestrator

log = logging.getLogger("aigc.api")


class StartBody(BaseModel):
    brief: str = Field(max_length=2000)
    requested_by: str = Field(default="", max_length=100)


class DecisionBody(BaseModel):
    decision: str
    by: str = Field(default="", max_length=100)
    note: str = Field(default="", max_length=1000)


def _local_inspector():
    if os.environ.get("VLLM_URL"):
        from .models_gpu import VllmInspector
        return VllmInspector()
    from .models_gpu import QwenInspector
    return QwenInspector()


def build_default() -> Orchestrator:
    backend = os.environ.get("AIGC_BACKEND", "mock")
    if backend == "none":
        return Orchestrator(None, None)
    if backend == "mock":
        from .generators import MockGenerator
        from .vlm_qa import ScriptedInspector
        ok = dict(product_visible=True, logo_area_clear=True, no_unwanted_text=True, no_deformation=True,
                  style_match=True, caption_tr="demo", caption_en="demo", tags=["demo"])
        return Orchestrator(MockGenerator(delay_s=float(os.environ.get("AIGC_MOCK_DELAY_S", "0"))),
                            ScriptedInspector([ok]))
    if backend == "diffusers":
        from .generators import DiffusersGenerator
        inspector = _local_inspector()
        # offload: SDXL and the checker share one GPU
        generator = DiffusersGenerator("sdxl", lora=os.environ.get("AIGC_LORA") or None, offload=True)
        return Orchestrator(generator, inspector, llm=inspector.complete)
    if backend == "comfy":
        from .generators import ComfyGenerator
        inspector = _local_inspector()
        workflow = ROOT / "workflows" / os.environ.get("AIGC_WORKFLOW", "sdxl_lora.json")
        return Orchestrator(ComfyGenerator(workflow, os.environ.get("COMFY_URL", "http://127.0.0.1:8188")),
                            inspector, llm=inspector.complete)
    if backend == "byteplus":
        from .byteplus import SeedreamGenerator
        from .config import brand_rules
        from .models_gpu import SeedInspector
        inspector = SeedInspector()
        return Orchestrator(SeedreamGenerator(trigger=brand_rules()["brand"]["trigger"]), inspector,
                            llm=inspector.complete)
    raise RuntimeError(f"unknown AIGC_BACKEND '{backend}'")


def create_app(orchestrator: Orchestrator | None = None, queue=None, keys: str | None = None) -> FastAPI:
    app = FastAPI(title="Brand-consistent AIGC pipeline")
    holder = {"o": orchestrator}
    if queue is None and os.environ.get("REDIS_URL"):
        from .jobs import JobQueue
        queue = JobQueue.from_env()
    ring = KeyRing(os.environ.get("AIGC_API_KEYS", "") if keys is None else keys)
    if os.environ.get("AIGC_REQUIRE_KEYS") and not ring.keys:
        raise RuntimeError("AIGC_REQUIRE_KEYS is set but AIGC_API_KEYS is empty")
    if not ring.keys:
        log.warning("no API keys set: anyone who can reach this port can use it")

    # ---- who is calling ------------------------------------------------------
    def caller(x_api_key: str = Header(default="")) -> Caller | None:
        if not ring.keys:
            return None
        found = ring.find(x_api_key)
        if not found:
            raise HTTPException(401, "missing or unknown X-API-Key")
        return found

    def approver(who: Caller | None = Depends(caller)) -> Caller | None:
        if who and who.role not in ("approve", "service"):
            raise HTTPException(403, f"'{who.name}' may not approve or export")
        return who

    # ---- calling the pipeline --------------------------------------------------
    def orch() -> Orchestrator:
        if holder["o"] is None:
            holder["o"] = build_default()
        return holder["o"]

    def call(method: str, *args):
        try:
            return getattr(orch(), method)(*args)
        except KeyError:
            raise HTTPException(404, "no such run")
        except IllegalTransition as exc:
            raise HTTPException(409, str(exc))
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except AuditError as exc:
            raise HTTPException(500, f"audit log is damaged: {exc}")

    def write(method: str, run_id: str, *args):
        """Like call(), but never while a worker is writing to the same run."""
        lock = queue.lock(run_id) if queue else None
        if lock and not lock.acquire(blocking=False):
            raise HTTPException(409, "a worker is busy with this run")
        try:
            return call(method, run_id, *args)
        finally:
            if lock:
                lock.release()

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        request_id, start = uuid.uuid4().hex[:12], time.monotonic()
        token = logs.context.set({"request_id": request_id})
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            if request.url.path not in ("/healthz", "/readyz", "/metrics"):
                log.info("request", extra={"method": request.method, "path": request.url.path, "status": status,
                                           "ms": round((time.monotonic() - start) * 1000, 1)})
            logs.context.reset(token)

    # ---- health ----------------------------------------------------------------
    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/readyz")
    def readyz():
        try:
            if queue:
                queue.r.ping()
        except Exception:
            raise HTTPException(503, "cannot reach Redis")
        return {"ok": True}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(_: Caller | None = Depends(caller)):
        stats = queue.stats() if queue else {}
        return "".join(f"# TYPE aigc_queue_{k} gauge\naigc_queue_{k} {v}\n" for k, v in stats.items())

    # ---- runs --------------------------------------------------------------------
    @app.post("/runs")
    def start(body: StartBody, who: Caller | None = Depends(caller)):
        by = who.name if who and who.role != "service" else body.requested_by
        return call("start", body.brief, by)

    @app.post("/jobs", status_code=202)
    def submit(body: StartBody, who: Caller | None = Depends(caller)):
        """Start a run and let a worker do it. Poll GET /runs/{run_id}."""
        if not queue:
            raise HTTPException(503, "no queue: set REDIS_URL")
        s = start(body, who)
        if s["state"] == "SPECIFIED":
            queue.put(s["run_id"])
        return s

    @app.post("/runs/{run_id}/queue", status_code=202)
    def requeue(run_id: str, _: Caller | None = Depends(caller)):
        if not queue:
            raise HTTPException(503, "no queue: set REDIS_URL")
        s = call("status", run_id)
        if s["state"] not in ("SPECIFIED", "GENERATED", "QA_FAILED"):
            raise HTTPException(409, f"nothing for a worker to do in {s['state']}")
        queue.put(run_id)
        return s

    @app.get("/queue")
    def queue_stats(_: Caller | None = Depends(caller)):
        return queue.stats() if queue else {}

    @app.get("/runs/{run_id}")
    def status(run_id: str, _: Caller | None = Depends(caller)):
        return call("status", run_id)

    @app.get("/runs/{run_id}/image")
    def image(run_id: str, _: Caller | None = Depends(caller)):
        s = call("status", run_id)
        if "image" not in s:
            raise HTTPException(404, "no image yet")
        return FileResponse(orch().runs_dir / run_id / s["image"])

    # ---- public assets, for a CDN -----------------------------------------------
    @app.get("/assets/{name}")
    def asset(name: str):
        """An exported picture: approved, watermarked and signed. No key, so a CDN can cache it.

        Only exported runs are served; anything else is a 404, never a picture that is not approved yet.
        An export never changes, so it may be cached for a year."""
        run_id = name.removesuffix(".png")
        if not name.endswith(".png") or not re.fullmatch(r"[0-9a-f]{12}", run_id):
            raise HTTPException(404)
        try:
            s = orch().status(run_id)
        except Exception:
            raise HTTPException(404)
        if s["state"] != "EXPORTED" or not Path(s["export"]).is_file():
            raise HTTPException(404)
        return FileResponse(s["export"], media_type="image/png",
                            headers={"Cache-Control": "public, max-age=31536000, immutable"})

    @app.post("/runs/{run_id}/generate")
    def generate(run_id: str, _: Caller | None = Depends(caller)):
        return write("generate", run_id)

    @app.post("/runs/{run_id}/check")
    def check(run_id: str, _: Caller | None = Depends(caller)):
        return write("check", run_id)

    @app.post("/runs/{run_id}/revise")
    def revise(run_id: str, _: Caller | None = Depends(caller)):
        return write("revise", run_id)

    @app.post("/runs/{run_id}/decision")
    def decision(run_id: str, body: DecisionBody, who: Caller | None = Depends(approver)):
        by, note = body.by, body.note
        if who and who.role == "approve":
            by = who.name  # the key says who decided, not the request
        elif who:
            note = f"[via {who.name}] {note}".strip()
        s = write("decide", run_id, body.decision, by, note)
        if queue and s["state"] == "QA_FAILED":  # changes requested: a worker tries again
            queue.put(run_id)
        return s

    @app.post("/runs/{run_id}/export")
    def export(run_id: str, _: Caller | None = Depends(approver)):
        return write("export", run_id)

    @app.get("/runs/{run_id}/audit")
    def audit(run_id: str, _: Caller | None = Depends(caller)):
        run_log = call("log", run_id)
        try:
            return run_log.verify()
        except AuditError as exc:
            raise HTTPException(500, f"audit log is damaged: {exc}")

    return app


if os.environ.get("AIGC_JSON_LOGS"):
    logs.setup()
app = create_app()
