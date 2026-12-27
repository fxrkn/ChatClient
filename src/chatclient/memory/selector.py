"""The selector: a small model that picks, before a reply, the notes it needs (or none).

It only returns numbers from the list it was shown, so it can't make anything up; a
wrong pick costs one reply and is gone with it. It first names what the message is about
("about"): a small model then mistakes a shared topic for the thing itself less often.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from chatclient.memory.tasks import parse_json
from chatclient.providers.base import ChatMessage

MAX_PICKS = 3
MAX_TOKENS = 200  # a few numbers; room for a model that wraps them in words

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "about": {"type": "string", "maxLength": 80},
        "notes": {"type": "array", "maxItems": MAX_PICKS, "items": {"type": "integer"}},
    },
    "required": ["about", "notes"],
}

SYSTEM = (
    "You decide which stored notes a character needs for their next reply. "
    "You only pick notes; you never write the reply."
)


def prompt(
    char: str,
    user: str,
    notes: Sequence[str],
    earlier: Sequence[tuple[str, str]],
    newest: str,
    in_mind: Sequence[int] = (),
) -> list[ChatMessage]:
    """``notes`` are numbered from 1; ``in_mind`` are the numbers used for the previous
    message. The list comes first and the newest message near the end: the start of the
    prompt stays the same between turns, which services can reuse."""
    listed = "\n".join(f"{i}. {text}" for i, text in enumerate(notes, 1))
    before = "\n".join(f"{who}: {text}" for who, text in earlier) or "(nothing yet)"
    mind = ""
    if in_mind:
        mind = (
            f"\nFor the previous message {char} had these notes in mind: "
            f"{', '.join(map(str, in_mind))}. They are needed again only if the newest "
            "message is still about them.\n"
        )
    task = f"""{char}'s notes:
{listed}

The conversation so far:
{before}

The newest message:
{user}: {newest}
{mind}
Which notes does {char} need to answer the newest message? Pick a note only if
- the newest message brings up the very thing the note tells of: by name, by a description that fits it, or by pointing back to it ("where did I put it?"); or
- without the note {char} would get something wrong that {user} expects them to know.
A shared topic is not enough: if {user} talks about some other book, a note about one particular book is not needed. Nor is a note needed just because it is about {user}, who writes every message: what it says must matter for this one.
Pick at most {MAX_PICKS}, the most needed first. Most messages need none; then the list is empty.
First say in a few words who or what exactly the newest message is about, then pick.
Return ONLY JSON: {{"about": "...", "notes": [numbers]}}"""
    return [ChatMessage("system", SYSTEM), ChatMessage("user", task)]


def parse(text: str, count: int) -> list[int]:
    """The picked numbers that are really in the list. Raises ValueError if the answer
    can't be read (that is a failure, not "none needed")."""
    data = parse_json(text)
    raw = data.get("notes") if data else None
    if not isinstance(raw, list):
        raise ValueError("the selector's answer was unreadable")
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not str(item).strip().lstrip("#").isdigit():
            continue
        n = int(str(item).strip().lstrip("#"))
        if 1 <= n <= count and n not in out:
            out.append(n)
    return out[:MAX_PICKS]
