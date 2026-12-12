"""Ray Serve on all GPUs of one machine: 1 replica vs one per GPU, then a replica killed mid-request.

    python scripts/ray_bench.py --jobs-per-gpu 4 --out results/ray/ray.json
    python scripts/ray_bench.py --fake 2 --gpus 0 ...   (no GPU: mock replicas, for a quick check)

Same image settings as the Redis-queue test (scripts/multi_gpu_test.sh): SDXL, 1024 px, 30 steps.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs-per-gpu", type=int, default=4)
    ap.add_argument("--fake", type=float, default=0, help="mock replicas that sleep this long (no GPU)")
    ap.add_argument("--replicas", type=int, default=0, help="default: number of GPUs")
    ap.add_argument("--kill-after", type=float, default=0, help="seconds into the kill run (default: about 1.5 jobs)")
    ap.add_argument("--only-kill", action="store_true", help="skip the scaling runs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ray
    from ray import serve

    from aigc.ray_serve import app

    ray.init(ignore_reinit_error=True, log_to_driver=False)
    n = a.replicas or (int(ray.cluster_resources().get("GPU", 0)) or 1)
    gpus = 0 if a.fake else 1
    params = dict(prompt="photo of a matte ceramic coffee cup on a wooden table, warm natural light",
                  negative="text, logo, blurry", steps=30, seed=0)
    result: dict = dict(date=time.strftime("%Y-%m-%d"), replicas_max=n, fake=a.fake,
                        ray=ray.__version__, runs=[])

    def run(replicas: int, jobs: int, kill_after: float | None = None, retries: int = 0) -> dict:
        t = time.perf_counter()
        handle = serve.run(app(replicas, fake_s=a.fake, gpus=gpus), name="sdxl", route_prefix=None)
        handle.generate.remote({**params, "steps": 2}).result()  # every replica loads on deploy; one warm-up call
        ready_s = round(time.perf_counter() - t, 1)
        pids = {handle.pid.remote().result() for _ in range(8 * replicas)}

        def one(i: int) -> dict:
            t0, errors = time.perf_counter(), []
            for _ in range(1 + retries):  # Ray Serve does not re-run a request whose replica died
                try:
                    handle.generate.remote({**params, "seed": i}).result(timeout_s=1800)
                    return dict(ok=True, s=round(time.perf_counter() - t0, 1), errors=errors)
                except Exception as exc:
                    errors.append(type(exc).__name__)
            return dict(ok=False, s=round(time.perf_counter() - t0, 1), errors=errors)

        t = time.perf_counter()
        with ThreadPoolExecutor(jobs) as pool:
            futures = [pool.submit(one, i) for i in range(jobs)]
            killed = None
            if kill_after is not None:
                time.sleep(kill_after)
                killed = sorted(pids)[-1]
                os.kill(killed, getattr(signal, "SIGKILL", signal.SIGTERM))
            rows = [f.result() for f in futures]
        wall = time.perf_counter() - t
        ok = sum(r["ok"] for r in rows)
        serve.delete("sdxl")
        out = dict(replicas=replicas, jobs=jobs, retries=retries, ok=ok, lost=jobs - ok,
                   failed_attempts=sum(len(r["errors"]) for r in rows), wall_s=round(wall, 1),
                   jobs_per_min=round(60 * ok / wall, 2), ready_s=ready_s, killed_pid=killed,
                   errors=sorted({e for r in rows for e in r["errors"]}))
        print(json.dumps(out), flush=True)
        return out

    if not a.only_kill:
        one_r = run(1, a.jobs_per_gpu)
        all_r = run(n, a.jobs_per_gpu * n)
        result["runs"] += [one_r, all_r]
        result["speed_up"] = round(all_r["jobs_per_min"] / one_r["jobs_per_min"], 2)
    # a replica killed while requests are in flight: Ray restarts it, but its requests fail unless retried.
    # Several jobs per replica, so the kill lands while work is queued and running.
    kill = a.kill_after or (a.fake / 2 if a.fake else 10.0)
    result["runs"].append(run(n, 4 * n, kill_after=kill))
    result["runs"].append(run(n, 4 * n, kill_after=kill, retries=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    serve.shutdown()


if __name__ == "__main__":
    main()
