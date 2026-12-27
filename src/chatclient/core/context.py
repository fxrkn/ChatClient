"""Prompt assembly under a token budget.

Layout of every request:
  system:  rules + character card + persona            (stable → cache-friendly)
           what the character remembers                (changes when a note is made)
           "Story so far" summaries of older messages  (changes only occasionally)
           current date (only without a character)
  history: as many recent messages as fit, verbatim
  newest user turn: the user's own words, untouched; only when there is something to
           add, a short background block goes in front of them (notes the selector
           added, time that passed), and the user's and the card's own note behind.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from chatclient.providers.base import ChatMessage
from chatclient.storage import Message
from chatclient.text import MESSAGE_OVERHEAD_TOKENS, estimate_tokens


@dataclass(frozen=True)
class StoryPart:
    """A summary covering messages ``start_id``..``end_id``."""

    start_id: int
    end_id: int
    text: str


@dataclass
class BuiltContext:
    messages: list[ChatMessage]
    estimated_tokens: int
    included: int  # history messages included
    dropped: int  # older history messages that did not fit
    story_parts: int = 0  # summaries standing in for older messages


def system_text(base_prompt: str, today: date | None, story: Sequence[StoryPart] = ()) -> str:
    text = base_prompt.strip()
    if story:
        text += "\n\n## Story so far (summary of earlier conversation)\n" + "\n\n".join(
            p.text.strip() for p in story
        )
    # Only the date (not the time) so the prompt prefix stays cache-friendly all day.
    if today is not None:
        text += f"\n\nCurrent date: {today.isoformat()} ({today.strftime('%A')})."
    return text


def with_background(
    user_text: str, background: str, user_name: str = "the user", after: str = ""
) -> str:
    """Put ``background`` in front of the newest user turn, and ``after`` behind it.

    Sent inside the user turn (not as a mid-history system message) because many local
    chat templates reject system messages there. The background (facts) is marked as not
    part of the user's message, so the reply doesn't answer it as if they had said it in
    the story. ``after`` holds the user's note and the card's own note: wishes for the
    story, not facts, so they come last, where they are read as such."""
    text = user_text
    if background.strip():
        text = f"[Background, not part of {user_name}'s message:\n{background.strip()}]\n\n{text}"
    if after.strip():
        text = f"{text}\n\n{after.strip()}"
    return text


def build_context(
    system_prompt: str,
    history: Sequence[Message],
    budget_tokens: int,
    today: date | None = None,
    background: str | None = None,
    story: Sequence[StoryPart] = (),
    user_name: str = "the user",
    after: str | None = None,
) -> BuiltContext:
    """Keep the newest messages that fit; the latest message is always included.

    ``story`` summaries are only used for messages that did *not* fit verbatim, so the
    model never reads the same events twice."""
    base_cost = estimate_tokens(system_text(system_prompt, today)) + MESSAGE_OVERHEAD_TOKENS
    story_cost = sum(estimate_tokens(p.text) + 2 for p in story)
    used = base_cost + story_cost
    if background:
        used += estimate_tokens(background) + MESSAGE_OVERHEAD_TOKENS
    if after:
        used += estimate_tokens(after) + 2
    picked: list[Message] = []
    for i, msg in enumerate(reversed(history)):
        cost = estimate_tokens(msg.content) + MESSAGE_OVERHEAD_TOKENS
        if i > 0 and used + cost > budget_tokens:
            break
        picked.append(msg)
        used += cost
    picked.reverse()

    first_visible = picked[0].id if picked else 0
    kept_story = [p for p in story if p.end_id < first_visible]
    used -= story_cost - sum(estimate_tokens(p.text) + 2 for p in kept_story)

    system = system_text(system_prompt, today, kept_story)
    msgs = [ChatMessage("system", system)] if system else []
    msgs += [ChatMessage(m.role, m.content) for m in picked if m.role in ("user", "assistant")]  # type: ignore[arg-type]
    if (background or after) and msgs and msgs[-1].role == "user":
        msgs[-1] = ChatMessage(
            "user", with_background(msgs[-1].content, background or "", user_name, after or "")
        )
    return BuiltContext(msgs, used, len(picked), len(history) - len(picked), len(kept_story))
