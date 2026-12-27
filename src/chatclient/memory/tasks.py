"""Prompts and parsing for background memory work, done by the "utility" model.

Here: how a background request is made, and the prompts for summaries. Each
is one short, focused request, so small local models handle them well, and parsing is
forgiving (code fences, chatter around the JSON, trailing commas). The notes have their
own modules: ``selector`` and ``extractor``.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from chatclient.providers.base import ChatMessage, GenParams, Provider, ThinkFilter, Usage

log = logging.getLogger(__name__)


TRUNCATED_STOPS = {"length", "max_tokens", "continuation", "model_context_window_exceeded"}
# Everything that ends a reply normally, across providers; anything else is a failure.
NORMAL_STOPS = {"stop", "end_turn", "stop_sequence", ""}


@dataclass
class Completion:
    """A finished background request, with what it cost and why it stopped."""

    text: str
    finish_reason: str = ""
    usage: Usage = field(default_factory=Usage)

    @property
    def truncated(self) -> bool:
        return self.finish_reason in TRUNCATED_STOPS

    @property
    def failed(self) -> bool:
        """Declined, blocked, or off the schema: the text must not be used."""
        return not self.truncated and self.finish_reason not in NORMAL_STOPS


async def complete(
    provider: Provider,
    model: str,
    messages: Sequence[ChatMessage],
    *,
    max_tokens: int = 700,
    temperature: float = 0.2,
    schema: dict[str, Any] | None = None,
) -> str:
    done = await complete_full(
        provider, model, messages, max_tokens=max_tokens, temperature=temperature, schema=schema
    )
    return done.text


async def complete_full(
    provider: Provider,
    model: str,
    messages: Sequence[ChatMessage],
    *,
    max_tokens: int = 700,
    temperature: float = 0.2,
    schema: dict[str, Any] | None = None,
) -> Completion:
    # No hidden reasoning: with a fixed budget a reasoning model would think it all
    # away and return nothing (seen with DeepSeek V4 Pro on OpenRouter).
    params = GenParams(
        temperature=temperature, max_tokens=max_tokens, json_schema=schema, reasoning=False
    )
    think = ThinkFilter()
    parts: list[str] = []
    done = Completion("")
    async for ev in provider.stream_chat(model, list(messages), params):
        if ev.text:
            parts.append(think.feed(ev.text))
        done.usage = ev.usage or done.usage
        done.finish_reason = (ev.finish_reason or done.finish_reason).lower()
    parts.append(think.flush())
    done.text = "".join(parts).strip()
    return done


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


# ── prompts ─────────────────────────────────────────────────────────────────

SYSTEM = (
    "You maintain the long-term memory of an ongoing chat or roleplay. "
    "Be precise and brief. Write in the same language as the conversation. "
    "Use names, never pronouns or 'the user'."
)


def transcript(lines: Sequence[tuple[str, str, str]]) -> str:
    """(day, speaker, text) → '[2026-11-12] Elif: …' lines; no day in a story."""
    return "\n".join(
        f"{f'[{day}] ' if day else ''}{who}: {text.strip()}" for day, who, text in lines
    )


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
