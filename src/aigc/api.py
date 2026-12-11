"""HTTP API for n8n. It has no login: bind it to localhost or put it behind a gateway.

    AIGC_BACKEND=mock   no GPU; placeholder images, checks always pass
    AIGC_BACKEND=comfy  real models; ComfyUI must be running at COMFY_URL
    AIGC_BACKEND=byteplus  BytePlus ModelArk; needs ARK_API_KEY; costs money
    uvicorn aigc.api:app --port 8000
"""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .audit import AuditError
from .config import ROOT
from .orchestrator import IllegalTransition, Orchestrator


class StartBody(BaseModel):
    brief: str
    requested_by: str


class DecisionBody(BaseModel):
    decision: str
    by: str
    note: str = ""


def build_default() -> Orchestrator:
    backend = os.environ.get("AIGC_BACKEND", "mock")
    if backend == "mock":
        from .generators import MockGenerator
        from .vlm_qa import ScriptedInspector
        ok = dict(product_visible=True, logo_area_clear=True, no_unwanted_text=True, no_deformation=True,
                  style_match=True, caption_tr="demo", caption_en="demo", tags=["demo"])
        return Orchestrator(MockGenerator(), ScriptedInspector([ok]))
    if backend == "comfy":
        from .generators import ComfyGenerator
        from .models_gpu import QwenInspector
        inspector = QwenInspector()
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


def create_app(orchestrator: Orchestrator | None = None) -> FastAPI:
    app = FastAPI(title="Brand-consistent AIGC pipeline")
    holder = {"o": orchestrator}

    def call(method: str, *args):
        if holder["o"] is None:
            holder["o"] = build_default()
        try:
            return getattr(holder["o"], method)(*args)
        except KeyError:
            raise HTTPException(404, "no such run")
        except IllegalTransition as exc:
            raise HTTPException(409, str(exc))
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except AuditError as exc:
            raise HTTPException(500, f"audit log is damaged: {exc}")

    @app.post("/runs")
    def start(body: StartBody):
        return call("start", body.brief, body.requested_by)

    @app.get("/runs/{run_id}")
    def status(run_id: str):
        return call("status", run_id)

    @app.post("/runs/{run_id}/generate")
    def generate(run_id: str):
        return call("generate", run_id)

    @app.post("/runs/{run_id}/check")
    def check(run_id: str):
        return call("check", run_id)

    @app.post("/runs/{run_id}/revise")
    def revise(run_id: str):
        return call("revise", run_id)

    @app.post("/runs/{run_id}/decision")
    def decision(run_id: str, body: DecisionBody):
        return call("decide", run_id, body.decision, body.by, body.note)

    @app.post("/runs/{run_id}/export")
    def export(run_id: str):
        return call("export", run_id)

    @app.get("/runs/{run_id}/audit")
    def audit(run_id: str):
        log = call("log", run_id)
        try:
            return log.verify()
        except AuditError as exc:
            raise HTTPException(500, f"audit log is damaged: {exc}")

    return app


app = create_app()
