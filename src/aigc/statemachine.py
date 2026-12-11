"""Transitions come from YAML. The machine, not an LLM, decides what may happen next."""
from __future__ import annotations


class IllegalTransition(RuntimeError):
    pass


class StateMachine:
    def __init__(self, cfg: dict):
        self.initial: str = cfg["initial"]
        self.terminal = set(cfg["terminal"])
        self.transitions: dict[str, dict[str, str]] = cfg["transitions"]
        known = set(self.transitions) | self.terminal
        for state, events in self.transitions.items():
            if state in self.terminal:
                raise ValueError(f"terminal state {state} has transitions")
            for event, target in events.items():
                if target not in known:
                    raise ValueError(f"{state}.{event} points to unknown state {target}")
        if self.initial not in known:
            raise ValueError(f"unknown initial state {self.initial}")

    def next(self, state: str, event: str) -> str:
        try:
            return self.transitions[state][event]
        except KeyError:
            allowed = sorted(self.transitions.get(state, {}))
            raise IllegalTransition(f"'{event}' is not allowed in {state}; allowed: {allowed}") from None
