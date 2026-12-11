"""Control-flow tests. No GPU, no models: images are mocks and VLM answers are scripted."""
import json

import httpx
import numpy as np
import pytest
from PIL import Image

from aigc import prompts, vlm_qa
from aigc.audit import AuditError, AuditLog, _digest
from aigc.blocklist import find_blocked
from aigc.comfy_client import ComfyClient, ComfyError, fill_workflow
from aigc.config import ROOT, brand_rules, pipeline_config
from aigc.generators import MockGenerator
from aigc.orchestrator import Orchestrator
from aigc.planner import plan, plan_by_rules
from aigc.schemas import GenParams
from aigc.statemachine import IllegalTransition, StateMachine
from aigc.vlm_qa import ScriptedInspector

GOOD = dict(product_visible=True, logo_area_clear=True, no_unwanted_text=True, no_deformation=True,
            style_match=True, caption_tr="fincan", caption_en="cup", tags=["coffee"])
BAD = {**GOOD, "no_deformation": False}
BRIEF = 'Sonbahar kampanyası için sıcak, kahvaltı masasında fincan görseli. Slogan: "Güne Kumrel ile başla"'


def make(tmp_path, answers, **kw):
    return Orchestrator(MockGenerator(), ScriptedInspector(answers), runs_dir=tmp_path, **kw)


# --- whole journeys ---------------------------------------------------------
def test_happy_path_needs_a_person(tmp_path):
    o = make(tmp_path, [GOOD])
    run = o.start(BRIEF, "ali")["run_id"]
    s = o.run(run)
    assert s["state"] == "AWAITING_APPROVAL" and s["attempts"] == 1
    with pytest.raises(IllegalTransition):
        o.export(run, tmp_path / "out")
    o.decide(run, "approve", "ali")
    s = o.export(run, tmp_path / "out", watermark=False, c2pa=False)
    assert s["state"] == "EXPORTED" and (tmp_path / "out" / f"{run}.png").exists()


def test_retry_changes_prompt_and_seed(tmp_path):
    o = make(tmp_path, [BAD, GOOD])
    run = o.start(BRIEF, "ali")["run_id"]
    s = o.run(run)
    assert s["state"] == "AWAITING_APPROVAL" and s["attempts"] == 2
    first, second = [r["data"]["params"] for r in o.log(run).verify() if r["event"] == "generate"]
    assert second["seed"] == first["seed"] + 1
    assert "one well formed cup" in second["prompt"] and "one well formed cup" not in first["prompt"]


def test_retries_run_out_then_person_gets_one_more(tmp_path):
    o = make(tmp_path, [BAD])
    run = o.start(BRIEF, "ali")["run_id"]
    s = o.run(run)
    assert s["state"] == "MANUAL_REVIEW" and s["attempts"] == 3
    with pytest.raises(IllegalTransition):
        o.decide(run, "approve", "ali")  # failed images can never be approved
    o.decide(run, "request_changes", "ali", "try again")
    s = o.run(run)
    assert s["attempts"] == 4 and s["state"] == "MANUAL_REVIEW"


def test_generator_crash_is_logged(tmp_path):
    o = make(tmp_path, [GOOD])
    o.generator.generate = lambda p: 1 / 0
    run = o.start(BRIEF, "ali")["run_id"]
    s = o.run(run)
    assert s["state"] == "FAILED" and "ZeroDivisionError" in s["error"]["error"]


@pytest.mark.parametrize("by", ["", "  ", "pipeline"])
def test_decision_needs_a_named_person(tmp_path, by):
    o = make(tmp_path, [GOOD])
    run = o.start(BRIEF, "ali")["run_id"]
    o.run(run)
    with pytest.raises(ValueError):
        o.decide(run, "approve", by)


def test_blocked_brief_and_blocked_llm_output(tmp_path):
    assert make(tmp_path, [GOOD]).start("Starbucks'taki gibi bir bardak", "ali")["state"] == "BLOCKED"
    llm = lambda s, u: '{"scene": "next to a Nespresso machine", "mood": "calm"}'
    assert make(tmp_path, [GOOD], llm=llm).start("sakin bir sahne", "ali")["state"] == "BLOCKED"


@pytest.mark.parametrize("run_id", ["../../etc", "zzz", "0" * 12])
def test_bad_run_ids(tmp_path, run_id):
    with pytest.raises(KeyError):
        make(tmp_path, [GOOD]).status(run_id)


# --- audit log --------------------------------------------------------------
def _edit(path, i, rehash=False, **changes):
    lines = path.read_text(encoding="utf-8").splitlines()
    rec = {**json.loads(lines[i]), **changes}
    if rehash:
        rec["this_hash"] = _digest(rec)
    lines[i] = json.dumps(rec, ensure_ascii=False)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("changes", [{"actor": "x"}, {"ts": "2020-01-01"}, {"data": {}}])
@pytest.mark.parametrize("rehash", [False, True])
def test_editing_a_record_is_detected(tmp_path, changes, rehash):
    log = AuditLog(tmp_path / "a.jsonl")
    for i in range(3):
        log.append("ali", "e", {"i": i})
    _edit(log.path, 1, rehash, **changes)
    with pytest.raises(AuditError):
        log.verify()


def test_deleting_records(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    head = [log.append("ali", "e", {"i": i}) for i in range(3)][-1]["this_hash"]
    lines = log.path.read_text().splitlines()
    log.path.write_text("\n".join([lines[0], lines[2]]) + "\n")
    with pytest.raises(AuditError):
        log.verify()
    log.path.write_text("\n".join(lines[:2]) + "\n")
    log.verify()  # cutting the tail is invisible to the chain alone...
    with pytest.raises(AuditError):
        log.verify(expected_head=head)  # ...but not to a saved head


def test_unicode_line_separator_in_brief(tmp_path):
    o = make(tmp_path, [GOOD])
    assert o.start("fincan görseli", "ali")["state"] == "SPECIFIED"


def test_tampered_run_cannot_continue(tmp_path):
    o = make(tmp_path, [BAD])
    run = o.start(BRIEF, "ali")["run_id"]
    o.run(run)
    _edit(o.log(run).path, -1, to="APPROVED")
    with pytest.raises(AuditError):
        o.export(run, tmp_path / "out")


# --- state machine ----------------------------------------------------------
def test_every_path_to_export_goes_through_approval():
    cfg = pipeline_config()["pipeline"]
    StateMachine(cfg)
    into = lambda target: {(s, e) for s, ev in cfg["transitions"].items() for e, t in ev.items() if t == target}
    assert into("EXPORTED") == {("APPROVED", "export")}
    assert into("APPROVED") == {("AWAITING_APPROVAL", "approve")}


def test_machine_rejects_unknown_target():
    with pytest.raises(ValueError):
        StateMachine({"initial": "A", "terminal": [], "transitions": {"A": {"x": "NOPE"}}})


# --- blocklist and planner --------------------------------------------------
@pytest.mark.parametrize("text", ["STARBUCKS bardağı", "kahve dünyası gibi", "Kıvanç Tatlıtuğ ile", "KIVANÇ TATLITUĞ",
                                  "Harry  Potter", "Spider-Man", "İLLY fincan", "çıplak"])
def test_blocked(text):
    assert find_blocked(text, brand_rules()["blocklist"])


@pytest.mark.parametrize("text", ["sıcak bir fincan kahve", "billy çerez", "illyria", "önemli bir hadise"])
def test_not_blocked(text):
    assert not find_blocked(text, brand_rules()["blocklist"])


def test_rules_planner():
    s = plan_by_rules(BRIEF)
    assert (s.season, s.scene, s.mood) == ("autumn", "on a rustic breakfast table", "cozy and warm")
    assert s.overlay_text == "Güne Kumrel ile başla"
    assert plan_by_rules("yazı masası").season == "none"
    assert plan_by_rules("yaz için dikey görsel").season == "summer"


def test_words_inside_the_slogan_do_not_steer_the_scene():
    assert plan_by_rules('Fincan görseli "Kış geldi"').season == "none"


@pytest.mark.parametrize("answer", ["no json", '{"scene": 5}', '{"scene":"a","mood":"b","aspect":"9:1"}', "[]"])
def test_bad_llm_output_falls_back(answer):
    assert plan(BRIEF, lambda s, u: answer)[1] == "rules_after_invalid_llm_output"


def test_prompt_is_short_enough_even_with_every_fix():
    p = prompts.build(plan_by_rules(BRIEF), brand_rules(), pipeline_config()["generation"], list(prompts.FIXES))
    assert len(p.prompt.split()) <= prompts.MAX_WORDS and "kmrl" in p.prompt


# --- quality gate -----------------------------------------------------------
@pytest.fixture
def image(tmp_path):
    path = tmp_path / "i.png"
    Image.new("RGB", (64, 64), "#C89F7B").save(path)
    return path


def check(image, answers, **kw):
    return vlm_qa.evaluate(image, "a cup", brand_rules(), ScriptedInspector(answers, **kw))


def test_accept(image):
    assert check(image, [GOOD]).decision == "accept"


@pytest.mark.parametrize("answers", [["garbage"], [{**GOOD, "product_visible": "yes"}], ["[]"],
                                     [{k: v for k, v in GOOD.items() if k != "tags"}]])
def test_invalid_vlm_answer_rejects(image, answers):
    r = check(image, answers)
    assert r.decision == "reject" and r.reasons[0].startswith("check_error")


def test_one_bad_answer_is_retried(image):
    assert check(image, ["sorry", f"```json\n{json.dumps(GOOD)}\n```"]).decision == "accept"


@pytest.mark.parametrize("kw, reason", [({"clip": 0.1}, "clip_score"), ({"clip": float("nan")}, "clip_score"),
                                        ({"nsfw": 0.9}, "nsfw"), ({"nsfw": float("nan")}, "nsfw")])
def test_scores_reject(image, kw, reason):
    assert reason in check(image, [GOOD], **kw).reasons


def test_required_item_rejects_even_with_high_score(image):
    r = check(image, [BAD])
    assert r.brand_score == 0.8 and r.reasons == ["no_deformation"]


def test_unreadable_image_rejects(tmp_path):
    p = tmp_path / "x.png"
    p.write_bytes(b"nope")
    assert check(p, [GOOD]).decision == "reject"


def test_palette():
    rules = brand_rules()["palette"]
    on = Image.new("RGB", (64, 64), "#6B3E26")
    off = Image.new("RGB", (64, 64), "#00FFFF")
    assert vlm_qa.palette_coverage(on, rules["colors"], 25) == 1.0
    assert vlm_qa.palette_coverage(off, rules["colors"], 25) == 0.0


def test_lab_reference_values():
    lab = vlm_qa._to_lab(np.array([[255, 255, 255], [255, 0, 0]]))
    assert np.allclose(lab, [[100, 0, 0], [53.24, 80.09, 67.20]], atol=0.1)


# --- ComfyUI ----------------------------------------------------------------
@pytest.mark.parametrize("path", sorted((ROOT / "workflows").glob("*.json")), ids=lambda p: p.stem)
def test_workflow_is_filled_and_wired(path):
    p = GenParams(prompt="PROMPT", negative="NEG", seed=7, width=896, height=1152)
    wf = fill_workflow(path, p)
    for node in wf.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in wf  # every link points to a real node
    by_title = {n["_meta"]["title"]: n["inputs"] for n in wf.values()}
    assert by_title["positive"]["text"] == "PROMPT"
    assert by_title["latent"]["width"] == 896
    assert by_title.get("sampler", by_title.get("sampler_fixed"))["seed"] == 7
    assert any(n["class_type"] == "SaveImage" for n in wf.values())


def _comfy(history):
    png = __import__("io").BytesIO()
    Image.new("RGB", (8, 8), "red").save(png, "PNG")

    def handler(req):
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1"})
        if req.url.path.startswith("/history"):
            return httpx.Response(200, json=history)
        return httpx.Response(200, content=png.getvalue())
    return ComfyClient(timeout=1, transport=httpx.MockTransport(handler))


def test_comfy_client_success_error_timeout():
    ref = {"filename": "a.png", "subfolder": "", "type": "output"}
    done = {"p1": {"status": {"status_str": "success", "completed": True}, "outputs": {"9": {"images": [ref]}}}}
    assert _comfy(done).run({})[0].size == (8, 8)
    fail = {"p1": {"status": {"status_str": "error", "messages": [["execution_error", {"m": "OOM"}]]}}}
    with pytest.raises(ComfyError, match="OOM"):
        _comfy(fail).run({})
    with pytest.raises(ComfyError, match="no result"):
        _comfy({}).run({})


# --- HTTP API and n8n -------------------------------------------------------
def test_api_journey(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from aigc.api import create_app
    monkeypatch.chdir(tmp_path)
    c = TestClient(create_app(make(tmp_path / "runs", [GOOD])))
    run = c.post("/runs", json={"brief": BRIEF, "requested_by": "n8n"}).json()["run_id"]
    assert c.post(f"/runs/{run}/export").status_code == 409  # not approved yet
    assert c.post(f"/runs/{run}/generate").json()["state"] == "GENERATED"
    assert c.post(f"/runs/{run}/check").json()["state"] == "AWAITING_APPROVAL"
    assert c.post(f"/runs/{run}/decision", json={"decision": "maybe", "by": "ali"}).status_code == 422
    assert c.post(f"/runs/{run}/decision", json={"decision": "approve", "by": "ali"}).json()["state"] == "APPROVED"
    assert len(c.get(f"/runs/{run}/audit").json()) == 5
    assert c.get("/runs/000000000000").status_code == 404


def test_n8n_file_is_consistent():
    wf = json.loads((ROOT / "n8n" / "aigc_pipeline.json").read_text(encoding="utf-8"))
    names = [n["name"] for n in wf["nodes"]]
    assert len(names) == len(set(names))
    for source, outputs in wf["connections"].items():
        assert source in names
        for branch in outputs["main"]:
            for link in branch:
                assert link["node"] in names
