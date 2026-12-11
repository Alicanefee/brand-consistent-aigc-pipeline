"""Job queue on Redis Streams.

Delivery is at least once. That is safe because a run's state lives in its audit log: a worker
that receives a half-finished run continues from the last recorded step.

A message holds only a run id. A worker that stops sending heartbeats loses its job to another
worker after `lease_s`; after `max_deliveries` failed tries the job goes to the dead list.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import redis

GROUP = "workers"


class LeaseLost(RuntimeError):
    """Another worker owns this job now; the old one must not write any more."""


@dataclass(frozen=True)
class Job:
    id: str
    run_id: str
    worker: str
    delivery: int


class JobQueue:
    def __init__(self, client: redis.Redis, name: str = "aigc", lease_s: float = 120, max_deliveries: int = 3):
        self.r, self.lease_s, self.max_deliveries = client, lease_s, max_deliveries
        self.name, self.stream, self.dead = name, f"{name}:jobs", f"{name}:dead"
        try:
            self.r.xgroup_create(self.stream, GROUP, id="0", mkstream=True)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    @classmethod
    def from_env(cls) -> JobQueue:
        client = redis.Redis.from_url(os.environ["REDIS_URL"], decode_responses=True, health_check_interval=30)
        return cls(client, lease_s=float(os.environ.get("AIGC_LEASE_S", "120")))

    def put(self, run_id: str) -> str:
        return self.r.xadd(self.stream, {"run_id": run_id})

    def take(self, worker: str, block_ms: int = 5000) -> Job | None:
        """An abandoned job first, then a new one, else None."""
        found = self.r.xautoclaim(self.stream, GROUP, worker, int(self.lease_s * 1000), "0-0", count=1)[1]
        if not found:
            reply = self.r.xreadgroup(GROUP, worker, {self.stream: ">"}, count=1, block=block_ms)
            found = reply[0][1] if reply else []
        if not found:
            return None
        id_, fields = found[0]
        pending = self.r.xpending_range(self.stream, GROUP, min=id_, max=id_, count=1)
        delivery = pending[0]["times_delivered"] if pending else 1
        job = Job(id_, fields["run_id"], worker, delivery)
        if delivery > self.max_deliveries:
            with self.r.pipeline(transaction=True) as p:
                p.xadd(self.dead, {"run_id": job.run_id, "job": job.id})
                p.xack(self.stream, GROUP, job.id)
                p.xdel(self.stream, job.id)
                p.execute()
            return None
        return job

    def owns(self, job: Job) -> bool:
        pending = self.r.xpending_range(self.stream, GROUP, min=job.id, max=job.id, count=1)
        return bool(pending) and pending[0]["consumer"] == job.worker

    def heartbeat(self, job: Job) -> None:
        if not self.owns(job):
            raise LeaseLost(job.run_id)
        # JUSTID renews the lease without counting as another delivery
        self.r.xclaim(self.stream, GROUP, job.worker, 0, [job.id], justid=True)

    def done(self, job: Job) -> None:
        with self.r.pipeline(transaction=True) as p:
            p.xack(self.stream, GROUP, job.id)
            p.xdel(self.stream, job.id)
            p.execute()

    def lock(self, run_id: str):
        """One writer per run. Shorter than the lease, so a crashed worker's lock is gone before its job returns."""
        return self.r.lock(f"{self.name}:lock:{run_id}", timeout=self.lease_s * 0.8, thread_local=False)

    def stats(self) -> dict:
        first = self.r.xrange(self.stream, count=1)
        age = max(0.0, time.time() - int(first[0][0].split("-")[0]) / 1000) if first else 0.0
        return {"outstanding": self.r.xlen(self.stream), "running": self.r.xpending(self.stream, GROUP)["pending"],
                "dead": self.r.xlen(self.dead), "oldest_s": round(age, 1)}
