"""Blocks real brands, people, protected characters and unsafe terms in prompts.

Whole-word match after folding case, accents and Turkish dotted/dotless i.
Known limits: Turkish suffixes glued on without an apostrophe, misspellings, and
descriptions without a name ("the green mermaid coffee chain") get through. That is
why generated images also go through VLM and NSFW checks and a human.
"""
from __future__ import annotations

import re
import unicodedata


def fold(text: str) -> str:
    text = text.replace("İ", "i").replace("I", "i").replace("ı", "i").lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def find_blocked(text: str, rules: dict[str, list[str]]) -> list[dict]:
    haystack = f" {fold(text)} "
    return [{"category": cat, "term": term}
            for cat, terms in rules.items() for term in terms
            if f" {fold(term)} " in haystack]
