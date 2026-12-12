"""The whole service path with BytePlus models and no GPU: queue -> workers -> Seedream -> Seed check -> approval
-> watermark + C2PA export, with the real Worker code.

    ARK_API_KEY=... python scripts/byteplus_queue_test.py --jobs 4 --workers 2 --out results/byteplus/queue.json

Redis: REDIS_URL if set, otherwise an in-process fakeredis (same commands, no server). Workers are threads in this
process; each has its own Seedream client, they share one checker (CLIP stays loaded once). The spend cap in
configs/byteplus.yaml applies to every client.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aigc.byteplus import SeedreamGenerator  # noqa: E402
from aigc.config import brand_rules  # noqa: E402
from aigc.jobs import JobQueue  # noqa: E402
from aigc.models_gpu import SeedInspector  # noqa: E402
from aigc.orchestrator import Orchestrator  # noqa: E402
from aigc.worker import Worker  # noqa: E402

BRIEFS = ["Sonbahar için sıcak bir kahvaltı masasında fincan", "Yağmurlu bir günde pencere kenarında fincan",
          "Sade bir ofis masasında sabah kahvesi", "Taş mutfak tezgahında öğleden sonra kahvesi"]
ENDS = {"AWAITING_APPROVAL", "MANUAL_REVIEW", "FAILED"}


def redis_client():
    if os.environ.get("REDIS_URL"):
        import redis
        return redis.Redis.from_url(os.environ["REDIS_URL"], decode_responses=True), "redis"
    import fakeredis
    return fakeredis.FakeRedis(decode_responses=True), "fakeredis (in process)"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="aigc_byteplus_"))
    r, kind = redis_client()
    queue = JobQueue(r, name="byteplus_test", lease_s=120)
    inspector = SeedInspector()
    trigger = brand_rules()["brand"]["trigger"]

    def orchestrator() -> Orchestrator:
        return Orchestrator(SeedreamGenerator(trigger=trigger), inspector, runs_dir=work / "runs", llm=inspector.complete)

    front = orchestrator()  # plays the API: creates runs and puts them on the queue
    workers = [Worker(queue, orchestrator(), name=f"w{i}") for i in range(a.workers)]
    threads = [threading.Thread(target=w.run, daemon=True) for w in workers]
    start = time.monotonic()
    runs = []
    for k in range(a.jobs):
        run = front.start(BRIEFS[k % len(BRIEFS)], "byteplus-test")["run_id"]
        queue.put(run)
        runs.append(run)
    for t in threads:
        t.start()
    states: dict = {}
    while time.monotonic() - start < a.timeout:
        states = {run: front.status(run) for run in runs}
        if all(s["state"] in ENDS for s in states.values()):
            break
        time.sleep(2)
    wall = time.monotonic() - start
    for w in workers:
        w.stop()

    finished = [run for run in runs if states[run]["state"] in ENDS - {"FAILED"}]
    export = None
    if finished and states[finished[0]]["state"] == "AWAITING_APPROVAL":
        run = finished[0]
        front.decide(run, "approve", "byteplus-test")
        export = front.export(run, out_dir=work / "outputs")
    chains_ok = all(front.log(run).verify() for run in runs)
    gens = [w.o.generator for w in workers]
    result = {
        "date": time.strftime("%Y-%m-%d"), "redis": kind, "jobs": a.jobs, "workers": a.workers,
        "wall_s": round(wall, 1), "jobs_per_min": round(60 * a.jobs / wall, 2),
        "states": {s: sum(st["state"] == s for st in states.values()) for s in {st["state"] for st in states.values()}},
        "attempts": [states[run]["attempts"] for run in runs],
        "lost": sum(states[run]["state"] not in ENDS for run in runs),
        "image_models_used": sorted({res.model for g in gens for res in g.results}),
        "models_skipped": {m: c for g in gens for m, c in g.skipped.items()},
        "images": sum(len(g.results) for g in gens),
        "image_seconds": [res.seconds for g in gens for res in g.results],
        "spend_counted_usd": round(sum(g.client.spent_usd for g in gens), 3),  # unpriced models count as unpriced_usd
        "exported": bool(export), "export_state": (export or {}).get("state"),
        "audit_logs_verified": bool(chains_ok),
        "queue": queue.stats(),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
