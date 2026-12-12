"""The memory engine: background "compiling" of the conversation, and recall per turn.

Background pipeline (after replies, paused while a reply streams):
  0. index        every message/memory/summary → a vector            (local, no LLM)
  1. memory_pass  facts with stable keys (a newer value replaces), events (utility LLM)
  2. segment/day/synopsis summaries                                     (utility LLM)

Memory records what happened and what is true; it draws no conclusions of its own.

Per turn (code only, milliseconds; no model call, so a reply never waits for memory):
  candidates  meaning + fuzzy text + names, over memories, raw old messages and
              day summaries
  recall      the best few, pinned memories first, as plain background next to the
              user's message
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from chatclient.config import Config
from chatclient.core.context import StoryPart
from chatclient.memory import tasks
from chatclient.memory.embed import Embedder, VectorIndex, pick_embedder, to_blob
from chatclient.memory.repo import (
    Job,
    Memory,
    MemoryRepo,
    Scope,
    Summary,
    normalize_key,
    same_value,
    search_text,
)
from chatclient.providers.base import ProviderError
from chatclient.providers.registry import ModelRef, ProviderRegistry, parse_model_ref
from chatclient.storage import Message, Session, Store
from chatclient.text import MESSAGE_OVERHEAD_TOKENS, estimate_tokens
from chatclient.timeutil import local_day, to_iso, utcnow
from chatclient.utility import utility_spec

log = logging.getLogger(__name__)

STRUGGLING_AFTER = 3  # failed memory jobs in a row before the user is told
LAST_OK_KEY = "memory_last_ok"  # when a memory job last succeeded
CURSOR_KEY = "memory_cursor:{session}"
NOW_KEY = "now:{session}"  # {"after": message id, "text": the moment the story is in}
NOW_LINES = 6  # the latest messages the "now" note is written from
MAX_ATTEMPTS = 3
MAX_PASS_MESSAGES = 30  # a long backlog is condensed from its most recent part
MAX_LINE_CHARS = 1200  # very long messages are shortened in prompts
QUOTE_CHARS = 240  # raw-message quotes in prompts
INDEX_BATCH = 64
CANDIDATES = {"memory": 12, "quote": 8, "day": 3}  # searched (and shown by /recall)
PICK = {"memory": 5, "quote": 2, "day": 1}  # of those, what goes into a turn
KNOWN_TOKENS = 400  # facts always in the system prompt (pinned + keyed)
RECENT_DAYS = 3  # day summaries always in the system prompt
# Semantic hits must be close in absolute terms and relative to the best hit; without a
# floor a nearest neighbour always exists. (MiniLM scores related pairs ~0.35-0.55.)
MIN_SIMILARITY = 0.3
RELATIVE_SIMILARITY = 0.7


def _close_enough(hits: list[tuple[int, float]]) -> list[int]:
    if not hits:
        return []
    floor = max(MIN_SIMILARITY, hits[0][1] * RELATIVE_SIMILARITY)
    return [i for i, s in hits if s >= floor]


def _fuse(lists: Sequence[Sequence[int]]) -> list[int]:
    """Reciprocal-rank fusion: items found by several searches, or ranked high, win."""
    score: dict[int, float] = defaultdict(float)
    for lst in lists:
        for rank, item in enumerate(lst):
            score[item] += 1.0 / (10 + rank)
    return sorted(score, key=lambda i: (-score[i], -i))


class MemoryUnavailable(Exception):
    """No model to do memory work with (nothing configured or selected)."""


@dataclass
class Candidates:
    memories: list[Memory] = field(default_factory=list)
    quotes: list[Message] = field(default_factory=list)
    days: list[Summary] = field(default_factory=list)

    def items(self) -> list[tuple[str, Any]]:
        return (
            [(f"M{m.id}", m) for m in self.memories]
            + [(f"Q{q.id}", q) for q in self.quotes]
            + [(f"D{d.id}", d) for d in self.days]
        )


@dataclass
class Recall:
    memories: list[Memory] = field(default_factory=list)
    quotes: list[Message] = field(default_factory=list)  # raw old messages
    days: list[Summary] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.memories) + len(self.quotes) + len(self.days)


@dataclass
class MemoryContext:
    story: list[StoryPart] = field(default_factory=list)  # for the system prompt
    recall: Recall = field(default_factory=Recall)
    background: str = ""  # the recall as plain text, next to the newest message
    known: str = ""  # always in mind: their history so far and the facts kept (system)


class MemoryEngine:
    def __init__(self, config: Config, store: Store, registry: ProviderRegistry):
        self.config = config
        self.cfg = config.memory
        self.store = store
        self.repo = MemoryRepo(store)
        self.registry = registry
        self.embedder: Embedder | None = None
        self.semantic = "off"  # off | waiting | loading | ready | failed
        self.index = VectorIndex()
        self.failures = 0  # memory jobs failed in a row (the model can't do the task)
        self.last_failure = ""
        self.repo.reset_stale_jobs()

    # ── semantic search setup ───────────────────────────────────────────────

    async def start_semantic(self, models_dir: Path) -> None:
        """Choose the embedding backend. Loading/downloading the model happens later, in
        the first background "index" job, never while the user waits for a reply."""
        ollama = next(
            (
                pc.base_url or "http://localhost:11434"
                for pc in self.registry.configs.values()
                if pc.type == "ollama"
            ),
            None,
        )
        try:
            self.embedder = await pick_embedder(self.cfg.embeddings, models_dir, ollama)
        except Exception:
            log.exception("choosing an embedding backend failed")
            self.embedder = None
        self.semantic = "waiting" if self.embedder else "off"
        if self.embedder:
            self.repo.enqueue(None, "index")

    def _ensure_index(self) -> None:
        if self.embedder and self.index.loaded_model != self.embedder.name:
            self.index.load(self.embedder.name, self.repo.all_vectors(self.embedder.name))

    async def _embed_query(self, text: str) -> list[float] | None:
        if self.embedder is None or self.semantic != "ready" or not text.strip():
            return None
        try:
            return (await self.embedder.embed([text[:2000]]))[0]
        except Exception:
            log.warning("query embedding failed", exc_info=True)
            return None

    # ── helpers ─────────────────────────────────────────────────────────────

    def scope(self, session: Session) -> Scope:
        if self.cfg.scope == "character" and session.character_id is not None:
            return Scope(session.id, session.character_id)
        return Scope(session.id, None)

    def today(self) -> date:
        return local_day(utcnow(), self.store.tz, self.store.day_boundary)

    def names(self, session: Session) -> tuple[str, str]:
        char = self.store.get_character(session.character_id)
        persona = self.store.get_character(session.persona_id)
        return (char.name if char else "Assistant"), (persona.name if persona else "User")

    def _lines(self, session: Session, msgs: Sequence[Message]) -> list[tuple[str, str, str]]:
        char, user = self.names(session)
        out = []
        for m in msgs:
            if (m.meta or {}).get("refused"):
                continue  # a declined reply is not part of the story
            text = (
                m.content if len(m.content) <= MAX_LINE_CHARS else m.content[:MAX_LINE_CHARS] + "…"
            )
            out.append((m.local_day, user if m.role == "user" else char, text))
        return out

    def utility_ref(self, session: Session) -> ModelRef:
        spec = utility_spec(self.store, self.config, session.model)
        if not spec:
            raise MemoryUnavailable("no model for memory work")
        return parse_model_ref(spec)

    def _kv_int(self, key: str) -> int:
        raw = self.store.kv_get(key)
        return int(raw) if raw and raw.isdigit() else 0

    def _valid_summaries(self, session: Session, kind: str, branch_ids: set[int]) -> list[Summary]:
        """Summaries of the active branch only (after /undo or edits, others are stale)."""
        return [
            s
            for s in self.repo.summaries(session.id, kind)
            if s.end_message_id is None or s.end_message_id in branch_ids
        ]

    def _unsummarised(self, session: Session, branch: list[Message]) -> list[Message]:
        """Older messages (outside the recent window) not yet covered by a segment summary."""
        ids = {m.id for m in branch}
        covered = max(
            (s.end_message_id or 0 for s in self._valid_summaries(session, "segment", ids)),
            default=0,
        )
        older = branch[: max(0, len(branch) - self.cfg.keep_recent_messages)]
        return [m for m in older if m.id > covered]

    async def _complete(
        self,
        ref: ModelRef,
        messages: list[Any],
        max_tokens: int = 700,
        schema: dict[str, Any] | None = None,
    ) -> str:
        provider = self.registry.get(ref.provider)
        return await tasks.complete(
            provider, ref.model, messages, max_tokens=max_tokens, schema=schema
        )

    # ── scheduling (after each reply) ───────────────────────────────────────

    def after_reply(self, session: Session) -> list[str]:
        """Queue whatever is due. Cheap: only counts and DB lookups."""
        if not self.cfg.enabled or session.private or session.head_message_id is None:
            return []
        queued: list[str] = []
        if session.character_id is not None and self.repo.enqueue(session.id, "now"):
            queued.append("now")
        if self.embedder and self.repo.enqueue(None, "index"):
            queued.append("index")
        branch = self.store.branch(session.head_message_id)
        ids = {m.id for m in branch}
        cursor = self._kv_int(CURSOR_KEY.format(session=session.id))
        new_replies = sum(1 for m in branch if m.id > cursor and m.role == "assistant")
        if new_replies >= self.cfg.every_exchanges and self.repo.enqueue(session.id, "memory_pass"):
            queued.append("memory_pass")
        pending = self._unsummarised(session, branch)
        pending_tokens = sum(estimate_tokens(m.content) for m in pending)
        if pending_tokens >= self.cfg.summarize_after_tokens and self.repo.enqueue(
            session.id, "segment"
        ):
            queued.append("segment")
        segments = self._valid_summaries(session, "segment", ids)
        synopsis = self._valid_summaries(session, "synopsis", ids)
        since = (synopsis[-1].end_message_id or 0) if synopsis else 0
        newer_segments = sum(1 for s in segments if (s.end_message_id or 0) > since)
        if newer_segments >= 4 and self.repo.enqueue(session.id, "synopsis"):
            queued.append("synopsis")
        have_days = {s.day for s in self.repo.summaries(session.id, "day")}
        for day in self.repo.days_with_messages(
            session.id, before=self.today().isoformat(), limit=5
        ):
            if day not in have_days and self.repo.enqueue(session.id, "day", {"day": day}):
                queued.append("day")
        return queued

    # ── running jobs ────────────────────────────────────────────────────────

    async def run_next(self) -> bool:
        """Run one queued job. Returns False when the queue is empty."""
        job = self.repo.next_job()
        if job is None:
            return False
        try:
            await self._run(job)
        except asyncio.CancelledError:
            self.repo.release_job(job.id)  # interrupted by the user: retry later, no penalty
            raise
        except (ProviderError, MemoryUnavailable, ValueError) as e:
            give_up = job.attempts + 1 >= MAX_ATTEMPTS or isinstance(e, MemoryUnavailable)
            delay = to_iso(utcnow() + timedelta(minutes=2 * (job.attempts + 1)))
            log.warning("memory job %s (%s) failed: %s", job.id, job.kind, e)
            self.repo.fail_job(job.id, str(e).split("\n")[0], delay, give_up)
            if job.kind != "index":
                self.failures += 1
                self.last_failure = str(e).split("\n")[0]
        except Exception as e:
            log.exception("memory job %s crashed", job.id)
            if job.kind == "index":
                self.semantic = "failed"
            self.repo.fail_job(job.id, f"{type(e).__name__}: {e}", None, True)
        else:
            self.repo.finish_job(job.id)
            if job.kind not in ("index", "now"):  # a short note says nothing of memory work
                self.failures = 0
                self.store.kv_set(LAST_OK_KEY, to_iso(utcnow()))  # older errors are stale
            if job.kind != "index" and self.embedder is not None:
                self.repo.enqueue(None, "index")  # new memories / summaries need vectors too
            if job.kind != "index":
                self.save_snapshot(job.session_id)
        return True

    @property
    def struggling(self) -> bool:
        """Memory work keeps failing: worth telling the user once (they can pick a
        utility model that copes better)."""
        return self.failures >= STRUGGLING_AFTER

    def save_snapshot(self, session_id: int | None) -> None:
        """Refresh the character's memory.jsonl (its folder keeps what memory learned)."""
        lib = self.store.library
        s = self.store.get_session(session_id) if session_id else None
        char = self.store.get_character(s.character_id) if s else None
        if lib is None or char is None or s is None or s.private:
            return
        try:
            lib.write_memory(self.store, char)
        except OSError:
            log.exception("could not write the memory snapshot of %s", char.name)

    async def run_all(self, limit: int = 100) -> int:
        n = 0
        while n < limit and await self.run_next():
            n += 1
        return n

    async def _run(self, job: Job) -> None:
        if job.kind == "index":
            await self._index()
            return
        session = self.store.get_session(job.session_id) if job.session_id else None
        if session is None or session.private or session.head_message_id is None:
            return
        ref = self.utility_ref(session)
        if job.kind == "now":
            await self._now(session, ref)
        elif job.kind == "memory_pass":
            await self._memory_pass(session, ref)
        elif job.kind == "segment":
            await self._segment(session, ref)
        elif job.kind == "synopsis":
            await self._synopsis(session, ref)
        elif job.kind == "day":
            await self._day(session, ref, str(job.payload.get("day", "")))
        # other kinds (e.g. "reflect", queued by older versions) are finished as done

    async def _index(self) -> None:
        """Stage 0: vectors for everything new (local model, no LLM)."""
        if self.embedder is None:
            return
        if self.semantic in ("waiting", "failed"):
            self.semantic = "loading"
        self._ensure_index()
        batch = self.repo.unindexed(self.embedder.name, INDEX_BATCH)
        if batch:
            vectors = await self.embedder.embed([text[:2000] for *_, text in batch])
            for (owner_type, owner_id, session_id, _text), vec in zip(batch, vectors, strict=True):
                blob = to_blob(vec)
                self.repo.save_vector(owner_type, owner_id, session_id, self.embedder.name, blob)
                self.index.add(owner_type, owner_id, session_id, blob)
        self.semantic = "ready"
        if len(batch) >= INDEX_BATCH:
            self.repo.enqueue(None, "index")  # more to do: continue in the next job

    async def _now(self, session: Session, ref: ModelRef) -> None:
        """Write down the moment the story is in (one or two plain sentences)."""
        assert session.head_message_id is not None
        branch = self.store.branch(session.head_message_id)
        recent = [m for m in branch if m.role in ("user", "assistant")][-NOW_LINES:]
        if not recent:
            return
        char, user = self.names(session)
        previous = self.now_text(session, {m.id for m in branch})
        raw = await self._complete(
            ref, tasks.now_prompt(char, user, previous, self._lines(session, recent)), 160
        )
        text = tasks.clean_now(raw)
        if not text:
            raise ValueError("the model wrote nothing about the current moment")
        self.store.kv_set(
            NOW_KEY.format(session=session.id),
            json.dumps({"after": recent[-1].id, "text": text}, ensure_ascii=False),
        )

    def now_text(self, session: Session, branch_ids: set[int]) -> str:
        """The latest "now" note, if it was written on this branch (not after an /undo)."""
        raw = self.store.kv_get(NOW_KEY.format(session=session.id))
        try:
            data = json.loads(raw) if raw else {}
        except ValueError:
            return ""
        return str(data.get("text") or "") if data.get("after") in branch_ids else ""

    async def _memory_pass(self, session: Session, ref: ModelRef) -> None:
        assert session.head_message_id is not None
        branch = self.store.branch(session.head_message_id)
        cursor_key = CURSOR_KEY.format(session=session.id)
        new = [m for m in branch if m.id > self._kv_int(cursor_key)][-MAX_PASS_MESSAGES:]
        if not new:
            return
        scope = self.scope(session)
        char, user = self.names(session)
        prompt = tasks.memory_pass_prompt(
            char, user, self.repo.recent_contents(scope),
            self._lines(session, new), self.repo.fact_keys(scope),
        )  # fmt: skip
        raw = await self._complete(ref, prompt, max_tokens=1200, schema=tasks.PASS_SCHEMA)
        if not raw.strip():
            raise ValueError(
                "the model returned no text (a reasoning model may have spent its budget "
                "thinking; a non-reasoning [models] utility avoids that)"
            )
        result = tasks.parse_pass(raw)
        if result is None:
            # What the model wrote, so the cause can be seen (it never was before).
            log.warning("unreadable memory notes from %s: %r", ref, raw[:3000])
            raise ValueError("the model's memory notes were unreadable")
        last = new[-1]
        for item in result.memories:
            said_by = self._speaker(item.said_by, char, user)
            dup = self.repo.find_duplicate(scope, item.content)
            if dup is not None and same_value(dup.value, item.value):
                self.repo.bump_importance(dup.id, item.importance)
                continue
            memory = self.repo.add_memory(
                scope, item.content, kind=item.kind, importance=item.importance,
                day=last.local_day, story_time=item.story_time, place=item.place,
                people=item.people, source_message_id=last.id, subject=item.subject,
                attribute=item.attribute, value=item.value, said_by=said_by, key=item.key,
            )  # fmt: skip
            old = self.repo.conflicting(scope, memory)
            if old is not None:
                # Same fact key, different value: the newer one wins and the older one
                # stays in /memory as outdated. Except that the character's word never
                # replaces the user's own (a made-up "your cat is called Tekir").
                if memory.said_by == "char" and old.said_by == "user":
                    self.repo.supersede(memory.id, old.id)
                else:
                    self.repo.supersede(old.id, memory.id)
        self.store.kv_set(cursor_key, str(last.id))

    @staticmethod
    def _speaker(raw: str | None, char: str, user: str) -> str | None:
        """Who said it, from whatever the model wrote (a name, "user", "char"…)."""
        if not raw:
            return None
        r = search_text(raw)
        if r == search_text(user) or r == "user":
            return "user"
        if r == search_text(char) or r in ("char", "character", "assistant", "ai"):
            return "char"
        return None

    async def _segment(self, session: Session, ref: ModelRef) -> None:
        assert session.head_message_id is not None
        pending = self._unsummarised(session, self.store.branch(session.head_message_id))
        chunk: list[Message] = []
        used = 0
        for m in pending:
            chunk.append(m)
            used += estimate_tokens(m.content)
            if used >= self.cfg.summarize_after_tokens * 2:
                break
        if not chunk:
            return
        char, user = self.names(session)
        text = await self._complete(
            ref, tasks.segment_prompt(char, user, self._lines(session, chunk))
        )
        if not text:
            raise ValueError("empty summary")
        self.repo.add_summary(
            session.id, "segment", text, start_message_id=chunk[0].id, end_message_id=chunk[-1].id
        )
        if len(chunk) < len(pending):  # old chats: work through the backlog chunk by chunk
            self.repo.enqueue(session.id, "segment")

    async def _synopsis(self, session: Session, ref: ModelRef) -> None:
        assert session.head_message_id is not None
        ids = {m.id for m in self.store.branch(session.head_message_id)}
        previous = self._valid_summaries(session, "synopsis", ids)
        since = (previous[-1].end_message_id or 0) if previous else 0
        newer = [
            s
            for s in self._valid_summaries(session, "segment", ids)
            if (s.end_message_id or 0) > since
        ]
        if not newer:
            return
        char, user = self.names(session)
        prev_text = previous[-1].content if previous else ""
        text = await self._complete(
            ref, tasks.synopsis_prompt(char, user, prev_text, [s.content for s in newer])
        )
        if not text:
            raise ValueError("empty synopsis")
        start = previous[-1].start_message_id if previous else newer[0].start_message_id
        self.repo.add_summary(
            session.id, "synopsis", text, start_message_id=start,
            end_message_id=newer[-1].end_message_id,
        )  # fmt: skip

    async def _day(self, session: Session, ref: ModelRef, day: str) -> None:
        rows = self.store.conn.execute(
            "SELECT id FROM messages WHERE session_id = ? AND local_day = ? ORDER BY id",
            (session.id, day),
        ).fetchall()
        msgs = [m for r in rows if (m := self.store.get_message(r[0]))][-80:]
        if len(msgs) < 2:
            return
        char, user = self.names(session)
        text = await self._complete(
            ref, tasks.day_prompt(char, user, day, self._lines(session, msgs))
        )
        if not text:
            raise ValueError("empty day summary")
        self.repo.add_summary(session.id, "day", text, day=day)

    # ── candidates (code, every turn, milliseconds) ─────────────────────────

    async def candidates(
        self,
        session: Session,
        text: str,
        branch: list[Message],
        visible: set[int],
        context: str = "",
    ) -> Candidates:
        """Things that may matter for ``text``: found by meaning, fuzzy text and names,
        among memories, raw old messages and day summaries. Messages still on screen,
        and memories from an abandoned branch, are left out."""
        scope = self.scope(session)
        sessions = self.repo.scope_sessions(scope)
        branch_ids = {m.id for m in branch}
        qvec = await self._embed_query(f"{text}\n{context}".strip())
        if qvec is not None:
            self._ensure_index()

        mlists: list[list[int]] = [self.repo.keyword_search(scope, text)]
        norm = search_text(text)
        names = [
            eid
            for eid, _name, n, _kind in self.repo.entities(scope)
            if len(n) >= 3 and re.search(rf"(?<!\w){re.escape(n)}", norm)
        ]
        if names:
            mlists.append(self.repo.memories_for_entities(names))
        qlists: list[list[int]] = [self.repo.message_keyword_search(sessions, text)]
        dlists: list[list[int]] = []
        if qvec is not None:
            owners = self._active_memory_ids(scope)
            mlists.append(
                _close_enough(self.index.search(qvec, owner_type="memory", owners=owners))
            )
            qlists.append(
                _close_enough(
                    self.index.search(
                        qvec, owner_type="message", sessions=sessions, exclude=visible
                    )
                )
            )
            day_ids = {d.id for d in self.repo.day_summaries_in(sessions)}
            dlists.append(
                _close_enough(self.index.search(qvec, owner_type="summary", owners=day_ids))
            )

        memories = []
        for mid in _fuse(mlists):
            m = self.repo.get_memory(mid)
            if m is None or m.outdated or m.kind == "insight":
                continue  # insights (older versions) are guesses: only recalled if pinned
            src = m.source_message_id
            if (
                m.session_id == session.id
                and src is not None
                and (src not in branch_ids or src in visible)
            ):
                continue  # from an undone branch, or still on screen anyway
            memories.append(m)
            if len(memories) >= CANDIDATES["memory"]:
                break
        quotes = []
        for qid in _fuse(qlists):
            if qid in visible:
                continue
            msg = self.store.get_message(qid)
            if msg is None or (msg.session_id == session.id and qid not in branch_ids):
                continue
            quotes.append(msg)
            if len(quotes) >= CANDIDATES["quote"]:
                break
        days = [d for i in _fuse(dlists)[: CANDIDATES["day"]] if (d := self.repo.get_summary(i))]
        return Candidates(memories, quotes, days)

    def _active_memory_ids(self, scope: Scope) -> set[int]:
        where, args = scope.where()
        rows = self.store.conn.execute(
            f"SELECT id FROM memories WHERE {where} AND superseded_by IS NULL", args
        ).fetchall()
        return {r[0] for r in rows}

    # ── what goes into the turn (code only, no model call) ──────────────────

    def _candidate_text(self, session: Session, item: Any) -> str:
        char, user = self.names(session)
        if isinstance(item, Memory):
            tag = " · ".join(x for x in (item.day, item.place, item.story_time) if x)
            return f"({tag}) {item.content}" if tag else item.content
        if isinstance(item, Message):
            who = user if item.role == "user" else char
            body = " ".join(item.content.split())[:QUOTE_CHARS]
            return f'({item.local_day}) {who}: "{body}"'
        return f"({item.day}) {item.content}"

    def forget_session(self, session_id: int) -> None:
        """Drop in-memory state for a session (its vectors leave the search index)."""
        self.index = VectorIndex()  # reloaded from the database on next use

    async def prepare(
        self,
        session: Session,
        text: str,
        branch: list[Message],
        visible: set[int] | None = None,
    ) -> MemoryContext:
        """Everything memory adds to this turn's prompt: the story so far, and what the
        character remembers that relates to the new message. ``branch`` ends with the
        user's new message (when there is one). No model is asked here, so the turn
        waits for nothing but the reply. A private session gets nothing."""
        if not self.cfg.enabled or session.private:
            return MemoryContext()
        visible = visible or set()
        story = self._story(session, {m.id for m in branch})
        known, in_known = self.known(session)
        rec = Recall()
        if text:
            earlier = branch[:-1] if branch and branch[-1].role == "user" else branch
            previous = next((m.content for m in reversed(earlier) if m.role == "assistant"), "")
            cands = await self.candidates(session, text, branch, visible, context=previous[-600:])
            rec = self._select(session, cands, in_known)
        self.repo.mark_used([m.id for m in rec.memories])
        background = self.format_recall(session, rec)
        now = self.now_text(session, {m.id for m in branch}) if text else ""
        if now and session.character_id is not None:
            background = f"Right now: {now}" + (f"\n\n{background}" if background else "")
        return MemoryContext(story=story, recall=rec, background=background, known=known)

    def known(self, session: Session) -> tuple[str, set[str]]:
        """What the character always has in mind, for the system prompt: how long the two
        have been talking with the last few days, and the facts kept. Facts only, in the
        same words every turn until something changes (cache-friendly). Also returns the
        ids it holds ("M3", "D7") so recall doesn't send them twice."""
        if not self.cfg.enabled or session.private or session.character_id is None:
            return "", set()
        scope = self.scope(session)
        char, user = self.names(session)
        today = self.today()
        ids: set[str] = set()
        parts: list[str] = []
        first = self.repo.first_day(scope)
        history = [f"## {char} and {user} so far"]
        if first is None or first >= today.isoformat():
            history.append(
                f"No earlier conversations between {char} and {user} are on record: before "
                "today, their shared past is only what the character sheet says."
            )
        else:
            history.append(f"They first talked on {first}.")
            for d in self.repo.recent_day_summaries(scope, today.isoformat(), RECENT_DAYS):
                ids.add(f"D{d.id}")
                history.append(f"- {_day_label(d.day or '', today)}: {d.content.strip()}")
        parts.append("\n".join(history))
        facts: list[str] = []
        used = 0
        about_user = f"{normalize_key(user)} "  # keys like "sam job", "sam cat name"
        for m in self.repo.known_facts(scope):
            if not m.pinned and not (m.slot or "").startswith(about_user):
                continue  # the user's own facts; the rest comes up when it's relevant
            cost = estimate_tokens(m.content) + 2
            if used + cost > KNOWN_TOKENS:
                break
            used += cost
            ids.add(f"M{m.id}")
            facts.append(f"- {m.content.strip()}")
        if facts:
            parts.append(f"## What {char} knows\n" + "\n".join(facts))
        return "\n\n".join(parts), ids

    def _story(self, session: Session, ids: set[int]) -> list[StoryPart]:
        synopsis = self._valid_summaries(session, "synopsis", ids)
        since = (synopsis[-1].end_message_id or 0) if synopsis else 0
        parts: list[StoryPart] = []
        if synopsis:
            s = synopsis[-1]
            parts.append(StoryPart(s.start_message_id or 0, s.end_message_id or 0, s.content))
        parts += [
            StoryPart(s.start_message_id or 0, s.end_message_id or 0, s.content)
            for s in self._valid_summaries(session, "segment", ids)
            if (s.end_message_id or 0) > since
        ]
        trimmed: list[StoryPart] = []
        used = 0
        for part in reversed(parts):  # keep the newest parts within the budget
            cost = estimate_tokens(part.text) + MESSAGE_OVERHEAD_TOKENS
            if used + cost > self.cfg.summary_tokens:
                break
            trimmed.insert(0, part)
            used += cost
        return trimmed

    def _select(self, session: Session, cands: Candidates, known: set[str] = frozenset()) -> Recall:
        """The best-ranked few within the token budget, leaving out what the system prompt
        already holds (``known``). Few on purpose: every item that doesn't matter
        competes with the conversation. Plain chats have no known part: pinned memories
        go here, first."""
        memories = [m for m in cands.memories if f"M{m.id}" not in known][: PICK["memory"]]
        # Quote only the user's own words. The character's old prose, quoted back, is
        # copied by small models (same images, same sentences) and feeds a loop; what it
        # said that matters is already in the memories.
        quotes = [q for q in cands.quotes if q.role == "user"][: PICK["quote"]]
        days = [d for d in cands.days if f"D{d.id}" not in known][: PICK["day"]]
        if session.character_id is None:
            scope = self.scope(session)
            pinned = [m for i in self.repo.pinned_ids(scope) if (m := self.repo.get_memory(i))]
            memories = pinned + [m for m in memories if m.id not in {p.id for p in pinned}]

        out = Recall()
        used = 0
        for kind, items in (("m", memories), ("d", days), ("q", quotes)):
            for item in items:
                cost = estimate_tokens(self._candidate_text(session, item)) + 8
                if used + cost > self.cfg.recall_tokens:
                    break
                used += cost
                {"m": out.memories, "d": out.days, "q": out.quotes}[kind].append(item)
        return out

    def format_recall(self, session: Session, rec: Recall) -> str:
        """What the character remembers, as plain information (no instructions)."""
        char, _user = self.names(session)
        lines: list[str] = []
        if rec.memories:
            lines.append(f"{char} remembers:")
            lines += [f"- {self._candidate_text(session, m)}" for m in rec.memories]
        if rec.quotes:
            lines.append("Said in earlier conversations:")
            lines += [f"- {self._candidate_text(session, q)}" for q in rec.quotes]
        for d in rec.days:
            lines.append(f"On {d.day}: {d.content}")
        return "\n".join(lines)

    # ── dates for /day (model, not rules) ───────────────────────────────────

    async def resolve_dates(self, session: Session, expression: str) -> list[str]:
        """ "yesterday", "12 October", "last week" → ISO days, via the utility model."""
        expression = expression.strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", expression):
            return [expression]
        ref = self.utility_ref(session)
        raw = await self._complete(ref, tasks.date_prompt(calendar(self.today()), expression), 120)
        data = tasks.parse_json(raw) or {}
        spans = tasks.parse_dates(data.get("dates"))
        return sorted({d.isoformat() for a, b in spans for d in _days(a, b)})


def _day_label(day: str, today: date) -> str:
    """ "2026-12-11 (Friday, yesterday)": the date, its weekday and how long ago."""
    try:
        d = date.fromisoformat(day)
    except ValueError:
        return day
    ago = (today - d).days
    when = "yesterday" if ago == 1 else f"{ago} days ago"
    return f"{day} ({d.strftime('%A')}, {when})"


def calendar(today: date, days: int = 14) -> str:
    """Today plus the previous two weeks, spelled out. Small models are unreliable at
    date arithmetic ("yesterday" came out one day off in --eval-memory); given the
    calendar as data, they only need to look the day up."""
    lines = [f"{today.isoformat()} {today.strftime('%A')} (today)"]
    for i in range(1, days):
        d = today - timedelta(days=i)
        lines.append(f"{d.isoformat()} {d.strftime('%A')}" + (" (yesterday)" if i == 1 else ""))
    return "\n".join(lines)


def _days(start: str, end: str, limit: int = 31) -> list[date]:
    try:
        a, b = date.fromisoformat(start), date.fromisoformat(end)
    except ValueError:
        return []
    n = min((b - a).days, limit - 1)
    return [a + timedelta(days=i) for i in range(max(0, n) + 1)]
