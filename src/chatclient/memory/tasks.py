"""Prompts and parsing for background memory work, done by the "utility" model.

Each task is one short, focused request, so small local models handle them well.
Output parsing is forgiving: code fences, chatter around the JSON, trailing commas,
importance as words or numbers… whatever small models produce, we try to use it.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field, field_validator

from chatclient.providers.base import ChatMessage, GenParams, Provider, ThinkFilter

log = logging.getLogger(__name__)


async def complete(
    provider: Provider,
    model: str,
    messages: Sequence[ChatMessage],
    *,
    max_tokens: int = 700,
    temperature: float = 0.2,
    schema: dict[str, Any] | None = None,
) -> str:
    # No hidden reasoning: with a fixed budget a reasoning model would think it all
    # away and return nothing (seen with DeepSeek V4 Pro on OpenRouter).
    params = GenParams(
        temperature=temperature, max_tokens=max_tokens, json_schema=schema, reasoning=False
    )
    think = ThinkFilter()
    parts: list[str] = []
    async for ev in provider.stream_chat(model, list(messages), params):
        if ev.text:
            parts.append(think.feed(ev.text))
    parts.append(think.flush())
    return "".join(parts).strip()


def parse_json(text: str) -> dict[str, Any] | None:
    """The first JSON object in ``text``, tolerating fences and trailing commas."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    blob = text[start : end + 1]
    for candidate in (blob, re.sub(r",\s*([}\]])", r"\1", blob)):
        try:
            data = json.loads(candidate)
            return data if isinstance(data, dict) else None
        except ValueError:
            continue
    return None


# ── output shapes ───────────────────────────────────────────────────────────
# Given to servers that can enforce them, small models stop writing broken JSON: the
# shape is fixed, the content is still entirely the model's. The parsers below stay
# lenient for servers that can't.

_STR = {"type": "string"}
# Every field is required and the optional ones may be null. Under an enforced shape a
# small model skips optional fields (no fact key was ever written), and a string-only
# field can't say "none", so it got "null (no time given, let's use…)" instead.
_STR_OR_NULL = {"type": ["string", "null"], "maxLength": 60}

PASS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            # Bounded: unbounded, a small model ran on until the token limit cut the JSON
            # off and the whole turn's memories were lost.
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "maxLength": 300},
                    "kind": {"type": "string", "enum": ["event", "fact", "preference",
                                                        "relationship", "plan", "place"]},
                    "importance": {"type": "integer", "minimum": 1, "maximum": 5},
                    "people": {"type": "array", "items": _STR},
                    "place": _STR_OR_NULL,
                    "story_time": _STR_OR_NULL,
                    "said_by": _STR,
                    "fact": {"anyOf": [
                        {"type": "object", "properties": {"key": _STR, "value": _STR},
                         "required": ["key", "value"]},
                        {"type": "null"},
                    ]},
                },
                "required": ["content", "kind", "importance", "people", "place",
                             "story_time", "said_by", "fact"],
            },
        },
    },
    "required": ["memories"],
}  # fmt: skip


class MemoryItem(BaseModel):
    content: str
    kind: str = "fact"
    importance: float = 0.5
    people: list[str] = Field(default_factory=list)
    place: str | None = None
    story_time: str | None = None
    # a checkable fact: subject's attribute is value ("Ali's cat" / "name" / "Pamuk")
    subject: str | None = None
    attribute: str | None = None
    value: str | None = None
    key: str | None = None  # stable fact key chosen by the model ("Ali.cat.name")
    said_by: str | None = None  # a name, "user" or "char"; mapped by the engine

    @field_validator("importance", mode="before")
    @classmethod
    def _importance(cls, v: Any) -> float:
        words = {"low": 0.3, "medium": 0.5, "high": 0.8, "critical": 1.0}
        if isinstance(v, str):
            v = words.get(v.strip().lower(), v)
        try:
            n = float(v)
        except (TypeError, ValueError):
            return 0.5
        return n / 5 if n > 1 else n  # the prompt asks for 1–5

    @field_validator("people", mode="before")
    @classmethod
    def _people(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            v = [p.strip() for p in v.split(",")]
        return [str(p).strip() for p in v or [] if str(p).strip()]

    @field_validator(
        "place", "story_time", "subject", "attribute", "value", "said_by", mode="before"
    )
    @classmethod
    def _optional(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        return None if s.lower() in ("", "null", "none", "n/a", "unknown", "-") else s


class PassResult(BaseModel):
    memories: list[MemoryItem] = Field(default_factory=list)


def _complete_objects(text: str) -> list[dict[str, Any]]:
    """The whole ``{...}`` items of a ``"memories": [`` array that was cut off: what came
    before the cut is still good."""
    start = text.find("[", max(text.find('"memories"'), 0))
    if start < 0:
        return []
    out: list[dict[str, Any]] = []
    depth, in_str, escape, begin = 0, False, False, -1
    for i in range(start + 1, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                begin = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[begin : i + 1])
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    out.append(obj)
        elif ch == "]" and depth == 0:
            break
    return out


def parse_pass(text: str) -> PassResult | None:
    data = parse_json(text)
    if data is None:
        salvaged = _complete_objects(text)
        if not salvaged:
            return None
        data = {"memories": salvaged}
    items = []
    for raw in data.get("memories") or []:
        if isinstance(raw, str):
            raw = {"content": raw}
        if isinstance(raw, dict) and isinstance(raw.get("fact"), dict):
            # {"fact": {"key": …, "value": …}} → flat fields
            fact = raw["fact"]
            raw = {**raw, **{k: fact.get(k) for k in ("key", "subject", "attribute", "value")}}
        if isinstance(raw, dict) and str(raw.get("content", "")).strip():
            try:
                items.append(MemoryItem.model_validate(raw))
            except ValueError as e:
                log.debug("skipping malformed memory %r: %s", raw, e)
    return PassResult(memories=items[:8])


# ── prompts ─────────────────────────────────────────────────────────────────

SYSTEM = (
    "You maintain the long-term memory of an ongoing chat or roleplay. "
    "Be precise and brief. Write in the same language as the conversation. "
    "Use names, never pronouns or 'the user'."
)


def transcript(lines: Sequence[tuple[str, str, str]]) -> str:
    """(day, speaker, text) → '[2026-11-12] Elif: …' lines."""
    return "\n".join(f"[{day}] {who}: {text.strip()}" for day, who, text in lines)


def memory_pass_prompt(
    char: str,
    user: str,
    known: Sequence[str],
    lines: Sequence[tuple[str, str, str]],
    fact_keys: Sequence[tuple[str, str]] = (),
) -> list[ChatMessage]:
    known_txt = "\n".join(f"- {k}" for k in known) or "(none yet)"
    keys_txt = "\n".join(f"- {k} = {v}" for k, v in fact_keys) or "(none yet)"
    task = f"""Characters: {char} (the AI) and {user}.

Already remembered (do NOT repeat these):
{known_txt}

Known fact keys (key = current value):
{keys_txt}

New conversation:
{transcript(lines)}

Return ONLY a JSON object:
{{"memories": [{{"content": "one self-contained sentence", "kind": "event|fact|preference|relationship|plan|place",
   "importance": 1-5, "people": ["names involved"], "place": "place name or null",
   "story_time": "time inside the story or null", "said_by": "{user} or {char}",
   "fact": {{"key": "stable key", "value": "its value"}} or null}}]}}

Rules: at most 6 memories; only lasting, new information worth remembering weeks later
(facts about {user}, promises, events, discoveries, feelings, names, places); skip small talk.
Record what happened or is true, in plain words. Never record how something was described:
no imagery, metaphors or style ("described X as a storm" is not a memory). If {char}
brings up a shared past event that is neither in this conversation nor already remembered,
it was probably made up: skip it.
Write each memory so it makes sense on its own.
For a fact that has one value at a time, fill "fact" with a short key in English such as
"{user}.cat.name", "{user}.job", "{user}.sister.city". If the fact is already in the known
fact keys, reuse that exact key, even when the new value is different (a changed or
contradicting value must be recorded under the same key)."""
    return [ChatMessage("system", SYSTEM), ChatMessage("user", task)]


def now_prompt(
    char: str, user: str, previous: str, lines: Sequence[tuple[str, str, str]]
) -> list[ChatMessage]:
    """The moment the story is in, in plain words (no JSON: nothing to break). The card
    only says how the story began; without this the character kept acting as if it were
    still the opening scene."""
    task = f"""Where things stood before: {previous or "(nothing yet: the story has just begun)"}

Latest part of the conversation between {char} and {user}:
{transcript(lines)}

Describe the moment the story is in now, in one or two short sentences: where {char} and
{user} are, what they are doing, how they are placed (apart, side by side, touching), and
how well they know each other (just met, friends, a couple…). Only what is true now; nothing
about what should happen next. Output only the sentences."""
    return [ChatMessage("system", SYSTEM), ChatMessage("user", task)]


def clean_now(text: str) -> str:
    """One or two sentences, no labels or quotes around them."""
    text = re.sub(r"^\s*(now|current moment|moment)\s*:\s*", "", text.strip(), flags=re.I)
    text = " ".join(text.strip().strip('"').split())
    return text[:400]


# ── dates for /day ──────────────────────────────────────────────────────────


def parse_dates(raw: Any) -> list[tuple[str, str]]:
    """``[{"from": ..., "to": ...}]`` (or bare ISO days) → up to three (from, to) spans."""
    out = []
    for d in raw or []:
        if isinstance(d, str):
            d = {"from": d, "to": d}
        if isinstance(d, dict):
            a, b = str(d.get("from") or ""), str(d.get("to") or d.get("from") or "")
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", a) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", b):
                out.append((a, b) if a <= b else (b, a))
    return out[:3]


def date_prompt(today: str, expression: str) -> list[ChatMessage]:
    task = f"""Calendar (newest first):
{today}

Which calendar days does this refer to: "{expression}"?
Return ONLY JSON: {{"dates": [{{"from": "YYYY-MM-DD", "to": "YYYY-MM-DD"}}]}}"""
    return [ChatMessage("system", SYSTEM), ChatMessage("user", task)]


def segment_prompt(
    char: str, user: str, lines: Sequence[tuple[str, str, str]]
) -> list[ChatMessage]:
    task = f"""Summarise this part of the conversation between {char} and {user} in 3-6 sentences:
what happened, where, who was involved, what changed between them, and any open threads.
Past tense. Output only the summary.

{transcript(lines)}"""
    return [ChatMessage("system", SYSTEM), ChatMessage("user", task)]


def synopsis_prompt(
    char: str, user: str, previous: str, segments: Sequence[str]
) -> list[ChatMessage]:
    parts = "\n\n".join(segments)
    task = f"""Write the "story so far" between {char} and {user} in at most 200 words,
merging the previous synopsis with the newer parts. Keep important names, places,
promises and how the relationship developed. Output only the synopsis.

Previous synopsis:
{previous or "(none)"}

Newer parts:
{parts}"""
    return [ChatMessage("system", SYSTEM), ChatMessage("user", task)]


def day_prompt(
    char: str, user: str, day: str, lines: Sequence[tuple[str, str, str]]
) -> list[ChatMessage]:
    task = f"""Summarise what {char} and {user} talked about and did on {day}, in 3-6 sentences.
Mention concrete things (places, people, decisions, feelings). Output only the summary.

{transcript(lines)}"""
    return [ChatMessage("system", SYSTEM), ChatMessage("user", task)]
