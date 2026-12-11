"""API keys: AIGC_API_KEYS="name:role:key,name:role:key".

submit   start and read runs
service  same, plus pass on a decision made by a named person (for n8n)
approve  same as submit, plus decide and export under its own name

Without AIGC_API_KEYS the API is open: for localhost only.
"""
from __future__ import annotations

import hmac
from dataclasses import dataclass

ROLES = ("submit", "service", "approve")


@dataclass(frozen=True)
class Caller:
    name: str
    role: str


class KeyRing:
    def __init__(self, text: str):
        self.keys: list[tuple[Caller, bytes]] = []
        for entry in filter(None, (e.strip() for e in text.split(","))):
            parts = entry.split(":")
            # the message must not contain the entry: it holds a secret
            if len(parts) != 3 or not parts[0] or parts[1] not in ROLES:
                raise ValueError(f"AIGC_API_KEYS: each entry must be name:role:key, with role one of {ROLES}")
            if len(parts[2]) < 24:
                raise ValueError(f"AIGC_API_KEYS: the key of '{parts[0]}' is shorter than 24 characters")
            self.keys.append((Caller(parts[0], parts[1]), parts[2].encode()))

    def find(self, key: str) -> Caller | None:
        match = None
        for caller, known in self.keys:  # check every key, so timing tells nothing
            if hmac.compare_digest(known, key.encode()):
                match = caller
        return match
