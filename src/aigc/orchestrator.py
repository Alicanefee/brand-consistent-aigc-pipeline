"""Runs one brief: plan -> generate -> check -> retry -> WAIT FOR A HUMAN -> export.

A run's state is never stored separately. It is rebuilt from the audit log, whose chain is
verified on every load, so a run with an edited log cannot continue.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Callable

from PIL import Image

from . import blocklist, governance, planner, prompts, vlm_qa
from .audit import AuditLog
from .config import brand_rules, pipeline_config
from .schemas import CreativeSpec, GenParams
from .statemachine import IllegalTransition, StateMachine

log = logging.getLogger("aigc.pipeline")
SYSTEM_ACTOR = "pipeline"
DECISIONS = ("approve", "request_changes", "reject")


class Orchestrator:
    def __init__(self, generator, inspector, runs_dir: str | Path = "runs", llm: Callable | None = None,
                 cfg: dict | None = None, brand: dict | None = None):
        self.generator, self.inspector, self.llm = generator, inspector, llm
        self.cfg, self.brand = cfg or pipeline_config(), brand or brand_rules()
        self.machine = StateMachine(self.cfg["pipeline"])
        self.max_attempts: int = self.cfg["pipeline"]["max_attempts"]
        self.runs_dir = Path(runs_dir)
        self.guard: Callable[[str], None] | None = None  # raises if this process may no longer write

    # ---- state ---------------------------------------------------------------
    def _dir(self, run_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{12}", run_id):
            raise KeyError(run_id)  # also stops path traversal through the API
        return self.runs_dir / run_id

    def log(self, run_id: str) -> AuditLog:
        path = self._dir(run_id) / "audit.jsonl"
        if not path.exists():
            raise KeyError(run_id)
        return AuditLog(path)

    def status(self, run_id: str) -> dict:
        records = self.log(run_id).verify()
        s = {"run_id": run_id, "state": records[-1]["to"], "attempts": 0, "brief": records[0]["data"]["brief"]}
        for r in records:
            event, d = r["event"], r["data"]
            if event == "generate":
                s["attempts"] += 1
                s["image"], s["backend"] = d["image"], d["backend"]
            elif event in ("specify", "revise"):
                s["spec"], s["params"] = d["spec"], d["params"]
            elif event in ("qa_pass", "qa_fail"):
                s["report"] = d
            elif event in DECISIONS:
                s["human"] = {"by": r["actor"], "decision": event, "note": d.get("note", "")}
            elif event == "export":
                s["export"] = d["file"]
            elif event == "error":
                s["error"] = d
        s["log_head"] = records[-1]["this_hash"]
        return s

    def _move(self, run_id: str, event: str, data: dict, actor: str = SYSTEM_ACTOR) -> dict:
        state = self.status(run_id)["state"]
        target = self.machine.next(state, event)
        if self.guard:
            self.guard(run_id)
        self.log(run_id).append(actor, event, data, **{"from": state, "to": target})
        log.info("transition", extra={"run": run_id, "event": event, "from": state, "to": target})
        return self.status(run_id)

    def _require(self, run_id: str, event: str) -> dict:
        """Check an event is legal BEFORE doing expensive work for it."""
        s = self.status(run_id)
        self.machine.next(s["state"], event)
        return s

    def _error(self, run_id: str, step: str, exc: Exception) -> dict:
        log.error("step failed", extra={"run": run_id, "step": step, "error_type": type(exc).__name__})
        return self._move(run_id, "error", {"step": step, "error": f"{type(exc).__name__}: {exc}"[:500]})

    # ---- steps ---------------------------------------------------------------
    def start(self, brief: str, requested_by: str) -> dict:
        brief, requested_by = brief.strip(), requested_by.strip()
        if not brief or not requested_by:
            raise ValueError("brief and requested_by are required")
        run_id = uuid.uuid4().hex[:12]
        AuditLog(self._dir(run_id) / "audit.jsonl").append(
            requested_by, "start", {"brief": brief}, **{"from": None, "to": self.machine.initial})
        hits = blocklist.find_blocked(brief, self.brand["blocklist"])
        if hits:
            return self._move(run_id, "block", {"stage": "brief", "hits": hits})
        try:
            spec, how = planner.plan(brief, self.llm)
            params = prompts.build(spec, self.brand, self.cfg["generation"])
        except Exception as exc:
            return self._error(run_id, "specify", exc)
        # an LLM can add a forbidden name that the brief did not contain
        hits = blocklist.find_blocked(f"{params.prompt} {spec.overlay_text}", self.brand["blocklist"])
        if hits:
            return self._move(run_id, "block", {"stage": "prompt", "hits": hits})
        return self._move(run_id, "specify", {"spec": spec.model_dump(), "planned_by": how,
                                              "params": params.model_dump()})

    def generate(self, run_id: str) -> dict:
        s = self._require(run_id, "generate")
        if self.generator is None:
            raise ValueError("this process has no models; use the queue")
        params = GenParams(**s["params"])
        file = self._dir(run_id) / f"attempt_{s['attempts'] + 1}.png"
        try:
            self.generator.generate(params).save(file)
        except Exception as exc:
            return self._error(run_id, "generate", exc)
        return self._move(run_id, "generate", {"image": file.name, "backend": self.generator.name,
                                               "params": params.model_dump()})

    def check(self, run_id: str) -> dict:
        s = self._require(run_id, "qa_pass")
        if self.inspector is None:
            raise ValueError("this process has no models; use the queue")
        report = vlm_qa.evaluate(self._dir(run_id) / s["image"], s["params"]["prompt"], self.brand, self.inspector)
        data = report.model_dump()
        (self._dir(run_id) / f"{Path(s['image']).stem}_qa.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return self._move(run_id, "qa_pass" if report.decision == "accept" else "qa_fail", data)

    def revise(self, run_id: str) -> dict:
        s = self._require(run_id, "revise")
        # a person may always ask for one more try; the machine alone may not
        asked_by_human = self.log(run_id).records()[-1]["event"] == "request_changes"
        if s["attempts"] >= self.max_attempts and not asked_by_human:
            return self._move(run_id, "exhaust", {"attempts": s["attempts"]})
        # Only known check names steer the prompt. VLM free text is never pasted into it.
        fixes = [r for r in s["report"]["reasons"] if r in prompts.FIXES]
        spec = CreativeSpec(**s["spec"])
        params = prompts.build(spec, self.brand, self.cfg["generation"], fixes, seed_offset=s["attempts"])
        return self._move(run_id, "revise", {"fixes": fixes, "spec": spec.model_dump(),
                                             "params": params.model_dump()})

    def run(self, run_id: str) -> dict:
        """Advance until a person is needed or the run ends."""
        steps = {"SPECIFIED": self.generate, "GENERATED": self.check, "QA_FAILED": self.revise}
        s = self.status(run_id)
        while s["state"] in steps:
            s = steps[s["state"]](run_id)
        return s

    def decide(self, run_id: str, decision: str, by: str, note: str = "") -> dict:
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}")
        if not by.strip() or by.strip() == SYSTEM_ACTOR:
            raise ValueError("a named person must decide")
        self._require(run_id, decision)
        return self._move(run_id, decision, {"note": note}, actor=by.strip())

    def export(self, run_id: str, out_dir: str | Path = "outputs", watermark: bool = True, c2pa: bool = True) -> dict:
        s = self._require(run_id, "export")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        final, tmp = out / f"{run_id}.png", out / f".{run_id}.unsigned.png"
        try:
            with Image.open(self._dir(run_id) / s["image"]) as im:
                image = im.convert("RGB")
            if watermark:
                image = governance.add_watermark(image)
            image.save(tmp)
            if c2pa:
                governance.sign_c2pa(tmp, final, model=s["backend"])
            else:
                image.save(final)
        except Exception as exc:
            return self._error(run_id, "export", exc)
        finally:
            tmp.unlink(missing_ok=True)
        return self._move(run_id, "export", {"file": final.as_posix(), "watermark": watermark, "c2pa": c2pa})


__all__ = ["Orchestrator", "IllegalTransition"]
