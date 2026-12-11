"""Measuring repetition (used by ``--eval-roleplay``): how much of a reply was already
written in recent replies. Word triples, so it works the same in any language."""

from __future__ import annotations

from collections.abc import Sequence

from chatclient.text import normalize_for_search

REPEAT_THRESHOLD = 0.45  # above this a reply is mostly recycled text


def _words(text: str) -> list[str]:
    return normalize_for_search(text).split()


def _triples(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def repetition(reply: str, previous: Sequence[str]) -> float:
    """How much of ``reply`` was already written in ``previous`` replies (0..1)."""
    new = _triples(_words(reply))
    if len(new) < 5:  # too short to judge
        return 0.0
    seen: set[tuple[str, ...]] = set()
    for p in previous:
        seen |= _triples(_words(p))
    return len(new & seen) / len(new)
