"""Text helpers: search normalisation and token estimation."""

from __future__ import annotations

import re
import unicodedata

# Characters with no decomposition that people commonly type without diacritics.
_EXTRA_FOLD = str.maketrans({"ß": "ss", "æ": "ae", "ø": "o", "đ": "d", "ł": "l", "œ": "oe"})
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'"})
_WS = re.compile(r"\s+")


def normalize_for_search(text: str) -> str:
    """Fold text for matching: case- and diacritic-insensitive.

    "Café Zoë" → "cafe zoe", so searching "cafe" finds "Café".
    """
    t = unicodedata.normalize("NFKC", text).translate(_APOSTROPHES)
    t = t.lower()
    t = unicodedata.normalize("NFD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.translate(_EXTRA_FOLD)
    return _WS.sub(" ", t).strip()


def estimate_tokens(text: str) -> int:
    """Conservative token estimate for when a provider can't count exactly.

    English averages ~4 chars/token; we use ~3 chars/token to stay on the safe side
    of context windows (names, punctuation and other scripts take more tokens).
    """
    if not text:
        return 0
    return len(text) // 3 + 1


MESSAGE_OVERHEAD_TOKENS = 4  # role markers / separators per message


def short_title(text: str, limit: int = 48) -> str:
    """A one-line session title derived from the first user message."""
    line = _WS.sub(" ", text).strip()
    if len(line) <= limit:
        return line
    cut = line[:limit].rsplit(" ", 1)[0]
    return (cut or line[:limit]) + "…"
