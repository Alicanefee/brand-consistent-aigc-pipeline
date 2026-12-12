"""Queue, worker, API keys and logs. Uses fakeredis; with TEST_REDIS_URL set, a real Redis."""
import json
import logging
import os
import threading
import time
import uuid

import pytest
from PIL import Image

from aigc import logs
from aigc.audit import AuditLog
from aigc.auth import KeyRing
from aigc.config import brand_rules
from aigc.generators import MockGenerator
from aigc.jobs import JobQueue, LeaseLost
from aigc.orchestrator import Orchestrator
from aigc.vlm_qa import ScriptedInspector, evaluate
from aigc.worker import Worker

GOOD = dict(product_visible=True, logo_area_clear=True, no_unwanted_text=True, no_deformation=True,
            style_match=True, caption_tr="fincan", caption_en="cup", tags=["coffee"])
BRIEF = "Sonbahar için sıcak, kahvaltı masasında fincan"
KEYS = "ali:approve:" + "a" * 24 + ",bot:submit:" + "b" * 24 + ",n8n:service:" + "c" * 24


def head(letter):
    return {"X-API-Key": letter * 24}


@pytest.fixture
def client():
    if url := os.environ.get("TEST_REDIS_URL"):
        import redis
        return redis.Redis.from_url(url, decode_responses=True)
    import fakeredis
    return fakeredis.FakeRedis(decode_responses=True)


def queue_on(client, lease_s=30.0, name=None, **kw):
    return JobQueue(client, name=name or "t" + uuid.uuid4().hex[:8], lease_s=lease_s, **kw)


def orchestrator(tmp_path, delay_s=0.0):
    return Orchestrator(MockGenerator(delay_s=delay_s), ScriptedInspector([GOOD]), runs_dir=tmp_path)


# --- queue --------------------------------------------------------------------
def test_worker_runs_a_job_and_stops_at_approval(tmp_path, client):
    q, o = queue_on(client), orchestrator(tmp_path)
    run = o.start(BRIEF, "ali")["run_id"]
    q.put(run)
    assert q.stats()["outstanding"] == 1
    assert Worker(q, o, "w1").handle(q.take("w1", 10)) is True
    assert o.status(run)["state"] == "AWAITING_APPROVAL"
    assert q.stats() | {"oldest_s": 0} == {"outstanding": 0, "running": 0, "dead": 0, "oldest_s": 0}


def test_a_job_is_given_to_one_worker_only(client):
    q = queue_on(client)
    q.put("a" * 12)
    assert q.take("w1", 10) and q.take("w2", 10) is None


def test_job_of_a_crashed_worker_moves_to_another_and_is_not_done_twice(tmp_path, client):
    q, o = queue_on(client, lease_s=0.3), orchestrator(tmp_path)
    run = o.start(BRIEF, "ali")["run_id"]
    q.put(run)
    assert q.take("crashed", 10)
    o.generate(run)  # it got this far
    time.sleep(0.4)
    job = q.take("w2", 10)
    assert job.run_id == run and job.delivery == 2
    assert Worker(q, o, "w2").handle(job) is True
    s = o.status(run)
    assert s["state"] == "AWAITING_APPROVAL" and s["attempts"] == 1  # went on from the saved step


def test_worker_that_lost_its_lease_cannot_write(tmp_path, client):
    q, o = queue_on(client, lease_s=0.3), orchestrator(tmp_path)
    run = o.start(BRIEF, "ali")["run_id"]
    q.put(run)
    old = q.take("slow", 10)
    time.sleep(0.4)
    new = q.take("w2", 10)
    with pytest.raises(LeaseLost):
        q.heartbeat(old)
    before = len(o.log(run).records())
    assert Worker(q, o, "slow").handle(old) is False
    assert len(o.log(run).records()) == before
    assert q.owns(new)


def test_heartbeat_keeps_a_long_job(tmp_path, client):
    q, o = queue_on(client, lease_s=0.6), orchestrator(tmp_path, delay_s=1.5)
    run = o.start(BRIEF, "ali")["run_id"]
    q.put(run)
    job = q.take("w1", 10)
    t = threading.Thread(target=Worker(q, o, "w1").handle, args=(job,))
    t.start()
    time.sleep(1.0)  # longer than the lease
    assert q.take("w2", 10) is None
    t.join()
    assert o.status(run)["state"] == "AWAITING_APPROVAL"


def test_job_that_keeps_failing_goes_to_the_dead_list(tmp_path, client):
    q, o = queue_on(client, lease_s=0.05, max_deliveries=2), orchestrator(tmp_path)
    q.put("f" * 12)  # no such run
    for _ in range(2):
        assert Worker(q, o, "w1").handle(q.take("w1", 10)) is False
        time.sleep(0.1)
    assert q.take("w1", 10) is None
    assert q.stats()["dead"] == 1 and q.stats()["outstanding"] == 0


def test_a_locked_run_is_left_for_later(tmp_path, client):
    q, o = queue_on(client), orchestrator(tmp_path)
    run = o.start(BRIEF, "ali")["run_id"]
    q.put(run)
    assert q.lock(run).acquire(blocking=False)
    assert Worker(q, o, "w1").handle(q.take("w1", 10)) is False
    assert o.status(run)["state"] == "SPECIFIED" and q.stats()["outstanding"] == 1


def test_many_jobs_many_workers(tmp_path, client):
    q = queue_on(client)
    o = orchestrator(tmp_path)
    runs = [o.start(BRIEF, "ali")["run_id"] for _ in range(12)]
    for run in runs:
        q.put(run)

    def work(name):
        worker = Worker(q, orchestrator(tmp_path), name)
        while job := q.take(name, 50):
            worker.handle(job)

    threads = [threading.Thread(target=work, args=(f"w{i}",)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for run in runs:
        assert o.status(run)["state"] == "AWAITING_APPROVAL" and o.status(run)["attempts"] == 1
    assert q.stats()["outstanding"] == 0


# --- API ------------------------------------------------------------------------
@pytest.fixture
def web(tmp_path, client, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from aigc.api import create_app
    monkeypatch.chdir(tmp_path)
    q = queue_on(client)
    app = create_app(Orchestrator(None, None, runs_dir=tmp_path / "runs"), queue=q, keys=KEYS)
    return TestClient(app), q, orchestrator(tmp_path / "runs")


def test_job_from_request_to_export(web):
    pytest.importorskip("c2pa")
    pytest.importorskip("imwatermark")
    c, q, o = web
    s = c.post("/jobs", json={"brief": BRIEF}, headers=head("b"))
    assert s.status_code == 202
    run = s.json()["run_id"]
    assert c.post(f"/runs/{run}/generate", headers=head("b")).status_code == 422  # the API has no models
    Worker(q, o, "w1").handle(q.take("w1", 10))
    assert c.get(f"/runs/{run}/image", headers=head("b")).headers["content-type"] == "image/png"
    decide = f"/runs/{run}/decision"
    # changes requested -> back in the queue on its own
    assert c.post(decide, json={"decision": "request_changes"}, headers=head("a")).json()["state"] == "QA_FAILED"
    Worker(q, o, "w1").handle(q.take("w1", 10))
    s = c.post(decide, json={"decision": "approve", "by": "someone else"}, headers=head("a")).json()
    assert s["human"]["by"] == "ali"  # the key decides who it was
    assert c.post(f"/runs/{run}/export", headers=head("a")).json()["state"] == "EXPORTED"


def test_keys_are_required_and_roles_hold(web):
    c, q, o = web
    assert c.post("/jobs", json={"brief": BRIEF}).status_code == 401
    assert c.get("/queue", headers=head("x")).status_code == 401
    assert c.get("/healthz").status_code == 200 and c.get("/readyz").status_code == 200
    run = c.post("/jobs", json={"brief": BRIEF}, headers=head("b")).json()["run_id"]
    Worker(q, o, "w1").handle(q.take("w1", 10))
    body = {"decision": "approve", "by": "Ayşe"}
    assert c.post(f"/runs/{run}/decision", json=body, headers=head("b")).status_code == 403
    assert c.post(f"/runs/{run}/export", headers=head("b")).status_code == 403
    human = c.post(f"/runs/{run}/decision", json=body, headers=head("c")).json()["human"]
    assert human["by"] == "Ayşe" and human["note"].startswith("[via n8n]")


def test_every_route_needs_a_key(web):
    c, _, _ = web
    open_routes = {"/healthz", "/readyz", "/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc", "/assets/{name}"}
    for path, methods in c.get("/openapi.json").json()["paths"].items():
        for method in methods:
            if path not in open_routes:
                r = c.request(method, path.replace("{run_id}", "0" * 12), json={})
                assert r.status_code == 401, (method, path)


def test_only_exported_pictures_are_public_and_cacheable(web):
    pytest.importorskip("c2pa")
    pytest.importorskip("imwatermark")
    c, q, o = web
    run = c.post("/jobs", json={"brief": BRIEF}, headers=head("b")).json()["run_id"]
    assert c.get(f"/assets/{run}.png").status_code == 404  # not made yet
    Worker(q, o, "w1").handle(q.take("w1", 10))
    assert c.get(f"/assets/{run}.png").status_code == 404  # made, not approved
    c.post(f"/runs/{run}/decision", json={"decision": "approve"}, headers=head("a"))
    assert c.get(f"/assets/{run}.png").status_code == 404  # approved, not exported
    c.post(f"/runs/{run}/export", headers=head("a"))
    r = c.get(f"/assets/{run}.png")  # no key
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert "immutable" in r.headers["cache-control"] and r.content[:4] == b"\x89PNG"
    for bad in ["x.png", f"{run}.jpg", f"../{run}.png", "0" * 12 + ".png"]:
        assert c.get(f"/assets/{bad}").status_code == 404


def test_blocked_brief_is_not_queued(web):
    c, q, _ = web
    assert c.post("/jobs", json={"brief": "Starbucks bardağı"}, headers=head("b")).json()["state"] == "BLOCKED"
    assert q.stats()["outstanding"] == 0


def test_decision_waits_for_the_worker(web):
    c, q, o = web
    run = c.post("/jobs", json={"brief": BRIEF}, headers=head("b")).json()["run_id"]
    Worker(q, o, "w1").handle(q.take("w1", 10))
    lock = q.lock(run)
    lock.acquire()
    assert c.post(f"/runs/{run}/decision", json={"decision": "approve"}, headers=head("a")).status_code == 409


def test_metrics(web):
    c, _, _ = web
    c.post("/jobs", json={"brief": BRIEF}, headers=head("b"))
    assert "aigc_queue_outstanding 1" in c.get("/metrics", headers=head("b")).text


@pytest.mark.parametrize("text", ["ali:approve", "ali:boss:" + "a" * 24, "ali:approve:short", ":approve:" + "a" * 24])
def test_bad_key_setup_is_refused_without_printing_the_key(text):
    with pytest.raises(ValueError) as error:
        KeyRing(text)
    assert "a" * 24 not in str(error.value) and "approve:" not in str(error.value)


def test_no_keys_when_required(monkeypatch):
    pytest.importorskip("fastapi")
    from aigc.api import create_app
    monkeypatch.setenv("AIGC_REQUIRE_KEYS", "1")
    with pytest.raises(RuntimeError):
        create_app(Orchestrator(None, None), keys="")


# --- logs --------------------------------------------------------------------------
def test_logs_are_json_and_do_not_contain_the_brief(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    o = orchestrator(tmp_path)
    o.run(o.start(BRIEF, "ali")["run_id"])
    token = logs.context.set({"worker": "w1"})
    lines = [json.loads(logs.JsonFormatter().format(r)) for r in caplog.records]
    logs.context.reset(token)
    assert [x["to"] for x in lines if x["message"] == "transition"] == ["SPECIFIED", "GENERATED", "AWAITING_APPROVAL"]
    assert all(x["worker"] == "w1" and x["severity"] == "INFO" for x in lines)
    assert "kahvaltı" not in json.dumps(lines, ensure_ascii=False)


# --- is it our product? ---------------------------------------------------------------
class Comparing(ScriptedInspector):
    similarity = 0.9

    def reference_similarity(self, image, references):
        return self.similarity


@pytest.mark.parametrize("similarity,decision", [(0.80, "accept"), (0.60, "reject"), (float("nan"), "reject")])
def test_reference_check(tmp_path, similarity, decision):
    (tmp_path / "ref").mkdir()
    Image.new("RGB", (64, 64), "#6B3E26").save(tmp_path / "ref" / "1.png")
    Image.new("RGB", (256, 256), "#C89F7B").save(tmp_path / "x.png")
    brand = brand_rules()
    brand["qa"]["reference_dir"] = str(tmp_path / "ref")
    inspector = Comparing([GOOD])
    inspector.similarity = similarity
    report = evaluate(tmp_path / "x.png", "cup", brand, inspector)
    assert report.decision == decision
    if decision == "reject":
        assert report.reasons == ["not_our_product"]
    # an inspector that cannot compare must not let the picture through
    assert evaluate(tmp_path / "x.png", "cup", brand, ScriptedInspector([GOOD])).decision == "reject"


def test_audit_still_verifies_after_queue_work(tmp_path, client):
    q, o = queue_on(client), orchestrator(tmp_path)
    run = o.start(BRIEF, "ali")["run_id"]
    q.put(run)
    Worker(q, o, "w1").handle(q.take("w1", 10))
    assert AuditLog(tmp_path / run / "audit.jsonl").verify()
