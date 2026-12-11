"""Append-only, hash-chained audit log (JSON Lines).

Every record stores the previous record's hash, so editing, reordering or deleting
a middle record breaks the chain. Cutting records off the END is not visible from
the chain alone: pass the head hash you saved elsewhere to verify(expected_head=...).
The chain is tamper-evident, not tamper-proof: someone who can rewrite the whole file
can also recompute every hash.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "GENESIS"


class AuditError(RuntimeError):
    pass


def _digest(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "this_hash"}  # the timestamp IS hashed
    text = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for n, line in enumerate(self.path.read_text(encoding="utf-8").split("\n")):
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AuditError(f"line {n + 1} is not valid JSON") from exc
        return out

    def append(self, actor: str, event: str, data: dict | None = None, **extra) -> dict:
        records = self.verify()
        record = {
            "seq": len(records),
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "actor": actor,
            "event": event,
            **extra,
            "data": data or {},
            "prev_hash": records[-1]["this_hash"] if records else GENESIS,
        }
        record["this_hash"] = _digest(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def verify(self, expected_head: str | None = None) -> list[dict]:
        """Return the records, or raise AuditError at the first broken link."""
        records, prev = self.records(), GENESIS
        for i, rec in enumerate(records):
            if rec.get("seq") != i:
                raise AuditError(f"record {i}: sequence number is {rec.get('seq')}")
            if rec.get("prev_hash") != prev:
                raise AuditError(f"record {i}: prev_hash does not match")
            if rec.get("this_hash") != _digest(rec):
                raise AuditError(f"record {i}: content was changed")
            prev = rec["this_hash"]
        if expected_head is not None and prev != expected_head:
            raise AuditError("log head does not match the saved head (records cut off?)")
        return records
