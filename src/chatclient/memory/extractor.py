"""The extractor: a model that turns a stretch of conversation into notes.

What it writes stays, so every note has to show its evidence: words copied from one of
the messages. Code looks them up; a note without them is dropped, and who said it and
when come from the message found, not from the model.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from chatclient.memory.tasks import parse_json
from chatclient.providers.base import ChatMessage
from chatclient.storage import Message

MAX_NOTES = 8
MAX_TOKENS = 1800
MAX_NOTE_CHARS = 400

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "notes": {
            "type": "array",
            "maxItems": MAX_NOTES,
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "maxLength": MAX_NOTE_CHARS},
                    "message": {"type": "integer"},
                    "quote": {"type": "string", "maxLength": 300},
                    "replaces": {"type": ["integer", "null"]},
                },
                "required": ["text", "message", "quote", "replaces"],
            },
        },
    },
    "required": ["notes"],
}

SYSTEM = (
    "You keep the long-term notes of a character in an ongoing chat or roleplay. "
    "You note only what was said or happened, precisely and briefly, in the language "
    "of the conversation."
)

# Words like "yesterday" are wrong as soon as time goes on. What replaces them depends on
# whose time it is: the calendar's, or the story's own.
DATED = (
    'Never write words like "yesterday" or "next week". When something was said or happened '
    "on the day of its message, leave the day out (it is kept separately); for any other day "
    "write the date as YYYY-MM-DD."
)
IN_STORY = (
    'Never write words like "yesterday" or "next week"; when the time matters, tie it to an '
    'event of the story ("the morning after the storm").'
)


@dataclass
class Draft:
    """A note as the model wrote it, not checked yet."""

    text: str
    message: int  # number of the message it says the quote is in
    quote: str
    replaces: int | None  # number of the kept note it says has changed


def _day(day: str) -> str:
    try:
        return f"{day}, {date.fromisoformat(day).strftime('%A')}"
    except ValueError:
        return day


def prompt(
    char: str,
    user: str,
    kept: Sequence[str],
    earlier: Sequence[tuple[str, str]],
    messages: Sequence[tuple[str, str, str]],
) -> list[ChatMessage]:
    """``messages`` are (day, speaker, text) and numbered from 1; so are the ``kept``
    notes, the ones closest to this stretch. In a story the day is empty."""
    known = "\n".join(f"{i}. {text}" for i, text in enumerate(kept, 1)) or "(none)"
    before = "\n".join(f"{who}: {text}" for who, text in earlier) or "(nothing)"
    new = "\n".join(
        f"[{i}] {f'({_day(day)}) ' if day else ''}{who}: {text}"
        for i, (day, who, text) in enumerate(messages, 1)
    )
    when = DATED if any(day for day, _, _ in messages) else IN_STORY
    task = f"""{char} is played by an AI; {user} is the person talking to them.

Notes {char} already has:
{known}

Earlier messages, only to understand the new ones (don't note anything from them):
{before}

New messages:
{new}

Which things from the new messages should {char} still know weeks from now? Facts about {user} and the people and things in their life, plans, promises, decisions, events that matter later, where {char} and {user} stand with each other.
Leave out small talk, passing moods and gestures, how something was described, whatever the notes above already say, and anything {char} claims about a shared past that the messages don't show.

For each one:
- "text": one sentence, in the language of the messages, that is clear on its own to someone who hasn't read the conversation. Use names instead of pronouns. Include what sets this person or thing apart from others of its kind (whose it is, colour, size, place). {when}
- "message": the number of the new message that shows it.
- "quote": the words in that message that show it, copied exactly.
- "replaces": the number of a note above, only if the new messages say that what it states is no longer so; otherwise null. More detail, or another thing of the same kind, does not replace a note.

At most {MAX_NOTES}. Often there is nothing worth keeping; then the list is empty.
Return ONLY JSON: {{"notes": [{{"text": "...", "message": 1, "quote": "...", "replaces": null}}]}}"""
    return [ChatMessage("system", SYSTEM), ChatMessage("user", task)]


def _whole_items(text: str) -> list[dict[str, Any]]:
    """The complete objects of a "notes" list that was cut off."""
    start = text.find("[", max(text.find('"notes"'), 0))
    out: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    pos = start + 1
    while start >= 0:
        pos = text.find("{", pos)
        if pos < 0:
            break
        try:
            obj, pos = decoder.raw_decode(text, pos)
        except ValueError:
            break
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    digits = str(value if value is not None else "").strip().strip("[]#")
    return int(digits) if digits.isdigit() else None


def parse(text: str) -> list[Draft] | None:
    """The notes in the model's answer; None if it can't be read at all."""
    data = parse_json(text)
    raw = data.get("notes") if data else None
    if not isinstance(raw, list):
        raw = _whole_items(text)
        if not raw:
            return None
    out = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        note, quote = str(item.get("text") or "").strip(), str(item.get("quote") or "").strip()
        if note and quote and len(note) <= MAX_NOTE_CHARS:
            out.append(
                Draft(note, _number(item.get("message")) or 0, quote, _number(item.get("replaces")))
            )
    return out[:MAX_NOTES]


_QUOTE_MARKS = "\"'“”‘’«»`*_"


def find_quote(quote: str, content: str) -> tuple[int, int] | None:
    """Where ``quote`` is in ``content``. The words must be the same and in the same
    order; case, spacing and the kind of quotation or emphasis marks may differ."""
    words = re.findall(rf"[^\s{re.escape(_QUOTE_MARKS)}]+", quote)
    if not words:
        return None
    gap = rf"[\s{re.escape(_QUOTE_MARKS)}]+"
    pattern = gap.join(re.escape(w) for w in words)
    m = re.search(rf"(?<!\w){pattern}(?!\w)", content, re.IGNORECASE)
    return m.span() if m else None


def locate(draft: Draft, messages: Sequence[Message]) -> tuple[Message, tuple[int, int]] | None:
    """The message that really holds the quote: the one the model named, or else the only
    other one that does."""
    if 1 <= draft.message <= len(messages):
        named = messages[draft.message - 1]
        if span := find_quote(draft.quote, named.content):
            return named, span
    found = [(m, span) for m in messages if (span := find_quote(draft.quote, m.content))]
    return found[0] if len(found) == 1 else None
