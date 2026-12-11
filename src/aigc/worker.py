"""Takes runs from the queue and advances each until a person is needed. One process per GPU.

    REDIS_URL=redis://localhost:6379/0 AIGC_BACKEND=mock python -m aigc.worker

SIGTERM finishes the current job, then exits. A killed worker's job moves to another worker.
"""
from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time

import redis

from . import logs
from .jobs import Job, JobQueue, LeaseLost

log = logging.getLogger("aigc.worker")


class Worker:
    def __init__(self, queue: JobQueue, orchestrator, name: str | None = None):
        self.queue, self.o = queue, orchestrator
        self.name = name or f"{socket.gethostname()}-{os.getpid()}"
        self.stopping = threading.Event()

    def stop(self, *_):
        log.info("stopping after the current job")
        self.stopping.set()

    def _beat(self, job: Job, lock, finished: threading.Event, lost: threading.Event) -> None:
        last_ok = time.monotonic()
        while not finished.wait(self.queue.lease_s / 5):
            try:
                self.queue.heartbeat(job)
                lock.extend(self.queue.lease_s * 0.8, replace_ttl=True)
                last_ok = time.monotonic()
            except (LeaseLost, redis.exceptions.LockError):
                lost.set()
                return
            except redis.RedisError:
                if time.monotonic() - last_ok > self.queue.lease_s * 0.7:
                    lost.set()  # cannot prove it still owns the job
                    return

    def handle(self, job: Job) -> bool:
        """True if the job is finished. Otherwise it stays in the queue and comes back after the lease."""
        lock = self.queue.lock(job.run_id)
        if not lock.acquire(blocking=False):
            log.info("run is busy elsewhere; will retry")
            return False
        finished, lost = threading.Event(), threading.Event()

        def guard(_run_id: str) -> None:  # called before every write to the audit log
            if lost.is_set() or not self.queue.owns(job):
                raise LeaseLost(job.run_id)

        threading.Thread(target=self._beat, args=(job, lock, finished, lost), daemon=True).start()
        start, self.o.guard = time.monotonic(), guard
        try:
            s = self.o.run(job.run_id)
            self.queue.done(job)
            log.info("job finished", extra={"state": s["state"], "attempts": s["attempts"],
                                            "seconds": round(time.monotonic() - start, 2)})
            return True
        except LeaseLost:
            log.warning("lease lost; another worker has this job")
        except Exception:
            log.exception("job failed; it will be retried")
        finally:
            finished.set()
            self.o.guard = None
            try:
                lock.release()
            except redis.RedisError:
                pass  # already expired
        return False

    def run(self) -> None:
        log.info("worker ready", extra={"worker": self.name})
        while not self.stopping.is_set():
            try:
                job = self.queue.take(self.name)
            except redis.RedisError:
                log.exception("cannot reach Redis; retrying")
                self.stopping.wait(5)
                continue
            if job is None:
                continue
            token = logs.context.set({"run_id": job.run_id, "worker": self.name, "delivery": job.delivery})
            try:
                self.handle(job)
            finally:
                logs.context.reset(token)
        log.info("worker stopped", extra={"worker": self.name})


def main() -> None:
    from .api import build_default
    logs.setup()
    worker = Worker(JobQueue.from_env(), build_default())
    signal.signal(signal.SIGTERM, worker.stop)
    signal.signal(signal.SIGINT, worker.stop)
    worker.run()


if __name__ == "__main__":
    main()
