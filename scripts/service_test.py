"""End-to-end test of a running service: submit jobs, wait, check every audit log.

    python scripts/service_test.py --url http://127.0.0.1:8000 --jobs 12
Keys come from SUBMIT_KEY and APPROVE_KEY.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import httpx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--backend", help="fail unless pictures came from this backend")
    ap.add_argument("--any-end", action="store_true", help="MANUAL_REVIEW counts as finished too (real models)")
    ap.add_argument("--export", action="store_true", help="approve and export the first run (test data only)")
    a = ap.parse_args()
    submit = httpx.Client(base_url=a.url, headers={"X-API-Key": os.environ["SUBMIT_KEY"]}, timeout=60)
    ends = {"AWAITING_APPROVAL", "MANUAL_REVIEW"} if a.any_end else {"AWAITING_APPROVAL"}

    assert httpx.get(f"{a.url}/queue").status_code == 401, "the service accepts callers without a key"
    start = time.monotonic()
    runs = []
    for _ in range(a.jobs):
        r = submit.post("/jobs", json={"brief": "Sonbahar için sıcak, kahvaltı masasında fincan"})
        r.raise_for_status()
        runs.append(r.json()["run_id"])
    states: dict = {}
    while time.monotonic() - start < a.timeout:
        states = {run: submit.get(f"/runs/{run}").json() for run in runs}
        if all(s["state"] in ends | {"FAILED"} for s in states.values()):
            break
        time.sleep(1)
    seconds = round(time.monotonic() - start, 1)
    bad = {run: s["state"] for run, s in states.items() if s["state"] not in ends}
    assert not bad, f"unfinished after {seconds} s: {bad}"

    pictures = []
    for run, s in states.items():
        records = submit.get(f"/runs/{run}/audit")
        assert records.status_code == 200, f"{run}: audit log does not verify"
        made = [r for r in records.json() if r["event"] == "generate"]
        assert len(made) == s["attempts"], f"{run}: a step was recorded twice"
        assert not a.backend or s["backend"] == a.backend, s["backend"]
        pictures.append(len(made))
    if a.export:
        approve = httpx.Client(base_url=a.url, headers={"X-API-Key": os.environ["APPROVE_KEY"]}, timeout=120)
        assert submit.post(f"/runs/{runs[0]}/decision", json={"decision": "approve"}).status_code == 403
        approve.post(f"/runs/{runs[0]}/decision", json={"decision": "approve"}).raise_for_status()
        s = approve.post(f"/runs/{runs[0]}/export").json()
        assert s["state"] == "EXPORTED", s
    stats = submit.get("/queue").json()
    assert stats["dead"] == 0, stats
    print(json.dumps({"jobs": a.jobs, "seconds": seconds, "pictures": sum(pictures), "lost": 0,
                      "repeated_steps": 0, "queue": stats}))


if __name__ == "__main__":
    main()
