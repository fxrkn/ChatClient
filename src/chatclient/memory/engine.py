"""The memory engine: the notes that go with a reply, and new ones from the conversation.

Everything that takes understanding is a model's job; code carries, checks and stores:

  notes     the store (``memory.notes``). All of them go with every reply while they fit
            in their share of the prompt: what isn't sent is forgotten.
  selector  only when they no longer fit: one small call before a reply that picks 0-3 of
            the ones left out (the oldest). The reply waits for it at most ``wait``
            seconds; a late pick serves the next message.
  extractor in the background, once enough was said or the chat is left: one call that
            turns the new stretch into notes, each with a quote code can find.

Each of the two has its own model, online or local. Without one that part doesn't run:
the engine never falls back to another model by itself.

The "story so far" is separate: summaries of this chat's own older messages, for when
they no longer fit in the prompt.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from chatclient.config import Config
from chatclient.core.context import StoryPart
from chatclient.memory import extractor, selector, tasks
from chatclient.memory.embed import Embedder, VectorIndex, pick_embedder, to_blob
from chatclient.memory.notes import Note, NoteStore, Scope
from chatclient.memory.repo import Job, MemoryRepo, Summary
from chatclient.providers.base import ProviderError
from chatclient.providers.registry import ModelRef, ProviderRegistry, is_local, parse_model_ref
from chatclient.storage import Message, Session, Store
from chatclient.text import MESSAGE_OVERHEAD_TOKENS, estimate_tokens, text_key
from chatclient.timeutil import local_day, to_iso, utcnow
from chatclient.utility import utility_spec

log = logging.getLogger(__name__)

SELECTOR, EXTRACTOR = "selector", "extractor"
MODEL_KEY = "memory_{role}_model"  # set in the app; wins over the config file
WAIT_KEY = "memory_wait"
OFF = "off"

STRUGGLING_AFTER = 3  # failures in a row before the user is told
LAST_OK_KEY = "memory_last_ok"  # when a memory job last succeeded
SKIPPED_KEY = "memory_skipped"  # messages the extractor model wouldn't or couldn't read
MAX_ATTEMPTS = 3
RETRY_PAUSE = timedelta(minutes=10)  # after giving up (no network, bad key…)
MAX_LINE_CHARS = 1200  # very long messages are shortened in summary prompts
CONTEXT_CHARS = 700  # …and in what the selector and extractor see around the new part
INDEX_BATCH = 64
SHORTLIST = 40  # the selector sees all notes up to this many, else the nearest ones
KEPT_SHOWN = 12  # the closest notes the extractor sees, so it doesn't repeat them
SCENE_LINES = 6  # messages before the newest one, for the selector
BEFORE_LINES = 4  # messages before the new stretch, for the extractor
SELECTOR_TIMEOUT = 60.0  # a late pick is still worth this much; then it is dropped
NOTES_SHARE = 0.25  # of the prompt budget: the notes that go with every reply
PINNED_TOKENS = 400  # pinned notes get at least this much, however small the budget
PICKED_TOKENS = 600  # room kept for the notes the selector adds
QUOTE_CHARS = 200  # of the words a note rests on, when it is sent


def _fuse(lists: Sequence[Sequence[int]]) -> list[int]:
    """Reciprocal-rank fusion: items found by several searches, or ranked high, win."""
    score: dict[int, float] = defaultdict(float)
    for lst in lists:
        for rank, item in enumerate(lst):
            score[item] += 1.0 / (10 + rank)
    return sorted(score, key=lambda i: (-score[i], -i))


class MemoryUnavailable(ValueError):
    """No model to do this work with."""


@dataclass
class Pick:
    """The selector's answer for one message (maybe still on its way)."""

    message_id: int
    task: asyncio.Task[list[int] | None]  # None: it failed
    used: bool = False  # in time for its own reply

    @property
    def answer(self) -> list[int] | None:
        if not self.task.done() or self.task.cancelled() or self.task.exception():
            return None
        return self.task.result()

    @property
    def ids(self) -> list[int]:
        return self.answer or []


@dataclass
class MemoryContext:
    story: list[StoryPart] = field(default_factory=list)  # for the system prompt
    always: list[Note] = field(default_factory=list)  # the ones that fit, in ``known``
    notes: list[Note] = field(default_factory=list)  # picked for this reply by the selector
    background: str = ""  # those notes as plain text, next to the newest message
    known: str = ""  # for the system prompt: how long they have known each other, the notes


class MemoryEngine:
    def __init__(self, config: Config, store: Store, registry: ProviderRegistry):
        self.config = config
        self.cfg = config.memory
        self.store = store
        self.repo = MemoryRepo(store)
        self.notes = NoteStore(store)
        self.registry = registry
        self.embedder: Embedder | None = None
        self.semantic = "off"  # off | waiting | loading | ready | failed
        self.index = VectorIndex()
        self.failures = {SELECTOR: 0, EXTRACTOR: 0}  # in a row
        self.last_failure = ""
        self._picks: dict[int, Pick] = {}  # by session
        self._paused_until = utcnow()
        self.repo.reset_stale_jobs()

    async def aclose(self) -> None:
        for sid in list(self._picks):
            self._drop_pick(sid)

    # ── models & settings ───────────────────────────────────────────────────

    def model_spec(self, role: str) -> str | None:
        """The model of the selector or extractor, or None: that part doesn't run."""
        saved = self.store.kv_get(MODEL_KEY.format(role=role))
        spec = saved or getattr(self.config.models, role)
        return None if spec == OFF else spec or None

    def undecided(self) -> bool:
        """The extractor was never set nor turned off: the user should hear about it."""
        return not (
            self.store.kv_get(MODEL_KEY.format(role=EXTRACTOR)) or self.config.models.extractor
        )

    def set_model(self, role: str, spec: str) -> None:
        """``spec``: "provider:model" or "off"."""
        if spec != OFF:
            ref = parse_model_ref(spec)
            self.registry.get(ref.provider)  # validates the provider
            spec = str(ref)
        self.store.kv_set(MODEL_KEY.format(role=role), spec)
        self.failures[role] = 0
        self._paused_until = utcnow()

    def is_local(self, spec: str) -> bool:
        pc = self.registry.configs.get(parse_model_ref(spec).provider)
        return pc is not None and is_local(pc)

    @property
    def wait(self) -> float:
        """Seconds a reply waits for the selector; 0 = never."""
        saved = self.store.kv_get(WAIT_KEY)
        return float(saved) if saved else self.cfg.wait

    def set_wait(self, seconds: float) -> None:
        if not 0 <= seconds <= SELECTOR_TIMEOUT:
            raise ValueError(f"the wait must be between 0 and {SELECTOR_TIMEOUT:.0f} seconds")
        self.store.kv_set(WAIT_KEY, str(float(seconds)))

    def _ref(self, role: str) -> ModelRef | None:
        spec = self.model_spec(role)
        return parse_model_ref(spec) if spec else None

    def utility_ref(self, session: Session) -> ModelRef:
        """For summaries and dates (/utility, else the chat model)."""
        spec = utility_spec(self.store, self.config, session.model)
        if not spec:
            raise MemoryUnavailable("no model for summaries")
        return parse_model_ref(spec)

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
        self.index_soon()

    def index_soon(self) -> None:
        if self.embedder is not None:
            self.repo.enqueue(None, "index")

    async def _nearest(
        self, scope: Scope, texts: Sequence[str], among: set[int], limit: int
    ) -> list[int]:
        """The notes closest to ``texts`` by meaning and by shared words. Finding them is
        code's job; judging whether they matter is the model's."""
        lists: list[list[int]] = []
        texts = [t for t in texts if t.strip()]
        for t in texts:
            lists.append([i for i in self.notes.search(scope, t) if i in among])
        if self.embedder is not None and self.semantic == "ready" and texts:
            try:
                vectors = await self.embedder.embed([t[:2000] for t in texts])
            except Exception:
                log.warning("query embedding failed", exc_info=True)
                vectors = []
            if self.index.loaded_model != self.embedder.name:
                self.index.load(self.embedder.name, self.notes.vectors(self.embedder.name))
            lists += [self.index.search(v, among, limit) for v in vectors]
        found = _fuse(lists)
        rest = sorted(among - set(found), reverse=True)  # not enough hits: the newest
        return (found + rest)[:limit]

    # ── helpers ─────────────────────────────────────────────────────────────

    def scope(self, session: Session) -> Scope:
        return Scope(session.uuid, session.character_id, self.cfg.scope == "character")

    def today(self) -> date:
        return local_day(utcnow(), self.store.tz)

    def names(self, session: Session) -> tuple[str, str]:
        char = self.store.get_character(session.character_id)
        persona = self.store.get_character(session.persona_id)
        return (char.name if char else "Assistant"), (persona.name if persona else "User")

    def _spoken(
        self, session: Session, msgs: Iterable[Message], limit: int
    ) -> list[tuple[str, str]]:
        """(speaker, text) of messages a memory model may see as context."""
        char, user = self.names(session)
        sealed = self.notes.sealed(session.uuid)
        return [
            (user if m.role == "user" else char, _short(m.content, limit))
            for m in msgs
            if m.uuid not in sealed and not _refused(m)
        ]

    def _lines(self, session: Session, msgs: Sequence[Message]) -> list[tuple[str, str, str]]:
        char, user = self.names(session)
        return [
            (
                self._day(session, m.local_day),
                user if m.role == "user" else char,
                _short(m.content, MAX_LINE_CHARS),
            )
            for m in msgs
            if not _refused(m)  # a declined reply is not part of the story
        ]

    @staticmethod
    def _day(session: Session, day: str | None) -> str:
        """The calendar day, for a chat without a character. A story keeps its own time:
        the days the user happened to write on say nothing about it."""
        return day or "" if session.character_id is None else ""

    def note_text(self, session: Session, note: Note) -> str:
        day = self._day(session, note.day)
        return f"({day}) {note.text}" if day else note.text

    def note_line(self, session: Session, note: Note) -> str:
        """A note as the chat model gets it: with the words it rests on, so there is less
        to fill in. Not after the user corrected it: the words may say the old thing."""
        line = f"- {self.note_text(session, note)}"
        quote = " ".join(note.quote.split())
        if quote and not note.locked and text_key(quote) not in text_key(note.text):
            char, user = self.names(session)
            line += f" {user if note.said_by == 'user' else char}: “{_short(quote, QUOTE_CHARS)}”"
        return line

    async def _ask(
        self, ref: ModelRef, messages: list[Any], max_tokens: int, schema: dict[str, Any] | None
    ) -> tasks.Completion:
        provider = self.registry.get(ref.provider)
        return await tasks.complete_full(
            provider, ref.model, messages, max_tokens=max_tokens, schema=schema
        )

    async def _summarise(self, ref: ModelRef, messages: list[Any], max_tokens: int = 700) -> str:
        done = await self._ask(ref, messages, max_tokens, None)
        if not done.text or done.failed:
            raise ValueError("the model wrote no summary")
        return done.text

    def _failed(self, role: str, why: str) -> None:
        self.failures[role] += 1
        self.last_failure = f"{role}: {why}"

    @property
    def struggling(self) -> bool:
        """The selector or extractor keeps failing: worth telling the user once."""
        return max(self.failures.values()) >= STRUGGLING_AFTER

    # ── 1. before a reply: the notes that go with it ────────────────────────

    async def prepare(
        self,
        session: Session,
        text: str,
        branch: list[Message],
        visible: set[int] | None = None,
        budget: int = 8192,
    ) -> MemoryContext:
        """Everything memory adds to this turn's prompt of ``budget`` tokens. ``branch``
        ends with the user's new message (when there is one, ``text``); messages in
        ``visible`` reach the model word for word, so notes from them add nothing. A
        private chat gets nothing."""
        if not self.cfg.enabled or session.private:
            return MemoryContext()
        visible = visible or set()
        always = self.always(session, visible, budget)
        ctx = MemoryContext(
            story=self._story(session, {m.id for m in branch}),
            always=always,
            known=self.known(session, always),
        )
        if text and branch and branch[-1].role == "user":
            ctx.notes = await self._choose(session, branch, visible, {n.id for n in always})
        if ctx.notes:
            char, _user = self.names(session)
            lines = "\n".join(self.note_line(session, n) for n in ctx.notes)
            ctx.background = f"{char} remembers:\n{lines}"
        return ctx

    def always(self, session: Session, visible: set[int], budget: int) -> list[Note]:
        """The notes that go with every reply, oldest first: the pinned ones, then the
        newest until their share of the budget is full."""
        notes = [n for n in self.notes.current(self.scope(session)) if n.pinned]
        notes += reversed(self._offered(session, visible, {n.id for n in notes}))
        room = int(budget * NOTES_SHARE)
        used, fits = 0, []
        for n in notes:
            used += estimate_tokens(self.note_line(session, n)) + 1
            if used > (max(room, PINNED_TOKENS) if n.pinned else room):
                break
            fits.append(n)
        return sorted(fits, key=lambda n: n.id)

    def reserve(self, session: Session, budget: int) -> int:
        """Tokens the notes may take of ``budget`` (the history gets what is left)."""
        if not self.cfg.enabled or session.private:
            return 0
        lines = [self.note_line(session, n) for n in self.notes.current(self.scope(session))]
        return min(
            sum(estimate_tokens(line) + 1 for line in lines),
            max(int(budget * NOTES_SHARE), PINNED_TOKENS) + PICKED_TOKENS,
        )

    # ── the selector, for the notes that don't fit ──────────────────────────

    async def _choose(
        self, session: Session, branch: list[Message], visible: set[int], sent: set[int]
    ) -> list[Note]:
        ref = self._ref(SELECTOR)
        if ref is None:
            return []
        message = branch[-1]
        before = self._picks.get(session.id)
        same = before is not None and before.message_id == message.id
        if same and (not before.task.done() or before.answer is not None):
            pick, before = before, None  # another reply to the same message
        else:
            if before is not None and (
                not before.task.done() or before.message_id not in {m.id for m in branch}
            ):
                self._drop_pick(session.id)  # too late, or for a message since undone
                before = None
            in_mind = before.ids if before else []
            pick = Pick(
                message.id,
                asyncio.ensure_future(self._select(ref, session, branch, visible, sent, in_mind)),
            )
            self._picks[session.id] = pick
        wait = self.wait
        if wait > 0 and not pick.task.done():
            await asyncio.wait({pick.task}, timeout=wait)
        if pick.task.done():
            pick.used = True
            ids = pick.ids
        else:  # still on its way: what came late for the previous message, if anything
            ids = before.ids if before is not None and not before.used else []
        offered = {n.id: n for n in self._offered(session, visible, sent)}  # as things are now
        return [offered[i] for i in ids if i in offered]

    def _offered(self, session: Session, visible: set[int], sent: set[int]) -> list[Note]:
        """Notes that could add something: not among the ``sent`` ones and not from a
        message the model reads anyway. Oldest first."""
        on_screen = {self.store.uuid_of_message(i) for i in visible}
        return [
            n
            for n in self.notes.current(self.scope(session))
            if n.id not in sent and (n.source_uuid is None or n.source_uuid not in on_screen)
        ]

    async def shortlist(
        self, session: Session, notes: list[Note], text: str, context: str, keep: Iterable[int] = ()
    ) -> list[Note]:
        """All notes while they are few, else the ones closest to the message, alone and
        together with what was just said. Oldest first, so the list changes little."""
        if len(notes) <= SHORTLIST:
            return notes
        ids = {n.id for n in notes}
        keep = [i for i in keep if i in ids]
        near = await self._nearest(
            self.scope(session), [text, f"{context}\n{text}"], ids, SHORTLIST
        )
        chosen = set((keep + [i for i in near if i not in keep])[:SHORTLIST])
        return [n for n in notes if n.id in chosen]

    async def _select(
        self,
        ref: ModelRef,
        session: Session,
        branch: list[Message],
        visible: set[int],
        sent: set[int],
        in_mind: list[int],
    ) -> list[int] | None:
        """Ask the selector. Never raises; None means it failed, and nothing is recalled."""
        try:
            async with asyncio.timeout(SELECTOR_TIMEOUT):
                notes = self._offered(session, visible, sent)
                if not notes:
                    return []
                earlier = self._spoken(session, branch[-SCENE_LINES - 1 : -1], CONTEXT_CHARS)
                newest = branch[-1].content
                last = earlier[-1][1] if earlier else ""
                shown = await self.shortlist(session, notes, newest, last, in_mind)
                char, user = self.names(session)
                mind = [i for i, n in enumerate(shown, 1) if n.id in in_mind]
                asked = selector.prompt(
                    char, user, [self.note_text(session, n) for n in shown], earlier,
                    _short(newest, MAX_LINE_CHARS * 2), mind,
                )  # fmt: skip
                done = await self._ask(ref, asked, selector.MAX_TOKENS, selector.SCHEMA)
                if done.failed:
                    raise ValueError(f"the model declined ({done.finish_reason})")
                picked = selector.parse(done.text, len(shown))
        except (ProviderError, ValueError, TimeoutError) as e:
            why = str(e).split("\n")[0] or "no answer in time"
            log.warning("selector failed: %s", why)
            self._failed(SELECTOR, why)
            return None
        except Exception as e:
            log.exception("selector crashed")
            self._failed(SELECTOR, f"{type(e).__name__}: {e}")
            return None
        self.failures[SELECTOR] = 0
        return [shown[i - 1].id for i in picked]

    async def try_recall(self, session: Session, text: str, branch: list[Message]) -> list[Note]:
        """/recall: what the selector would pick for a message like this, of all notes."""
        ref = self._ref(SELECTOR)
        if ref is None:
            raise MemoryUnavailable("no selector model")
        said = Message(0, session.id, None, "user", text, "", "")
        ids = await self._select(ref, session, [*branch, said], set(), set(), [])
        if ids is None:
            raise ValueError(self.last_failure)
        notes = {n.id: n for n in self._offered(session, set(), set())}
        return [notes[i] for i in ids if i in notes]

    def _drop_pick(self, session_id: int) -> None:
        pick = self._picks.pop(session_id, None)
        if pick is not None and not pick.task.done():
            pick.task.cancel()

    def known(self, session: Session, notes: Sequence[Note] = ()) -> str:
        """``notes`` for the system prompt, where they go with every reply. The same words
        every turn until something changes (cache-friendly)."""
        if not notes or not self.cfg.enabled or session.private:
            return ""
        plain = session.character_id is None
        title = "Keep in mind" if plain else f"What {self.names(session)[0]} remembers"
        lines = "\n".join(self.note_line(session, n) for n in notes)
        return f"## {title}\nOldest first:\n{lines}"

    # ── 2. the extractor: in the background ────────────────────────────────────

    def after_reply(self, session: Session) -> list[str]:
        """Queue whatever is due. Cheap: only counts and DB lookups."""
        if not self.cfg.enabled or session.private or session.head_message_id is None:
            return []
        queued: list[str] = []
        branch = self.store.branch(session.head_message_id)
        if self._ref(EXTRACTOR) is not None:
            self.notes.begin(session.uuid, branch)
            unread = self.notes.unread(session.uuid, branch)
            due = _tokens(unread) >= self.cfg.write_after_tokens
            if due and utcnow() >= self._paused_until and self.repo.enqueue(session.id, "notes"):
                queued.append("notes")
        if _tokens(
            self._unsummarised(session, branch)
        ) >= self.cfg.summarize_after_tokens and self.repo.enqueue(session.id, "segment"):
            queued.append("segment")
        ids = {m.id for m in branch}
        synopsis = self._valid_summaries(session, "synopsis", ids)
        since = (synopsis[-1].end_message_id or 0) if synopsis else 0
        newer = [
            s
            for s in self._valid_summaries(session, "segment", ids)
            if (s.end_message_id or 0) > since
        ]
        if len(newer) >= 4 and self.repo.enqueue(session.id, "synopsis"):
            queued.append("synopsis")
        return queued

    def leave(self, session: Session) -> bool:
        """The chat is being left: note what is still unread, however little. (When the
        app closes, the job waits in the database for the next start.)"""
        if not self.cfg.enabled or session.private or self._ref(EXTRACTOR) is None:
            return False
        branch = self.store.branch(session.head_message_id)
        if not self.notes.unread(session.uuid, branch):
            return False
        return self.repo.enqueue(session.id, "notes", {"all": True})

    async def _write(self, job: Job, session: Session) -> None:
        ref = self._ref(EXTRACTOR)
        if ref is None:
            return  # turned off meanwhile: the messages stay unread
        everything = bool(job.payload.get("all"))
        branch = self.store.branch(session.head_message_id)
        unread = self.notes.unread(session.uuid, branch)
        if not unread or (not everything and _tokens(unread) < self.cfg.write_after_tokens):
            return
        stretch: list[Message] = []
        for m in unread:
            stretch.append(m)
            size = _tokens(stretch)
            # end on a reply if possible: a question alone says little
            if size >= self.cfg.write_after_tokens and (
                m.role == "assistant" or size >= self.cfg.write_after_tokens * 2
            ):
                break
        await self._write_stretch(ref, session, branch, stretch, may_split=True)
        rest = unread[len(stretch) :]
        if rest and (everything or _tokens(rest) >= self.cfg.write_after_tokens):
            self.repo.enqueue(session.id, "notes", {**job.payload, "after": stretch[-1].id})

    async def _write_stretch(
        self,
        ref: ModelRef,
        session: Session,
        branch: list[Message],
        stretch: list[Message],
        *,
        may_split: bool,
    ) -> None:
        told = [m for m in stretch if not _refused(m)]
        drafts: list[extractor.Draft] | None = []
        kept: list[Note] = []
        why = ""
        if told:
            scope = self.scope(session)
            kept = await self._kept_near(session, told)
            at = next(i for i, m in enumerate(branch) if m.id == stretch[0].id)
            before = self._spoken(session, branch[max(0, at - BEFORE_LINES) : at], CONTEXT_CHARS)
            char, user = self.names(session)
            asked = extractor.prompt(
                char, user, [self.note_text(session, n) for n in kept], before,
                [
                    (self._day(session, m.local_day), user if m.role == "user" else char, m.content)
                    for m in told
                ],
            )  # fmt: skip
            done = await self._ask(ref, asked, extractor.MAX_TOKENS, extractor.SCHEMA)
            if done.failed:
                drafts, why = None, f"the model declined ({done.finish_reason})"
            elif done.truncated and may_split and len(stretch) > 1:
                drafts, why = None, "the answer was cut off"
            else:
                drafts = extractor.parse(done.text)
                why = "" if drafts is not None else "the model's notes were unreadable"
        if drafts is None:
            log.warning("extractor %s: %s", ref, why)
            if may_split and len(stretch) > 1:  # maybe only one half is the problem
                half = len(stretch) // 2
                for part in (stretch[:half], stretch[half:]):
                    await self._write_stretch(ref, session, branch, part, may_split=False)
                return
            self._failed(EXTRACTOR, why)
            self.store.kv_set(SKIPPED_KEY, str(self.skipped + len(stretch)))
            self.notes.mark_read(session.uuid, stretch)
            return
        now = self.store.get_session(session.id)
        if now is None or now.private:
            return  # deleted or made private while the model was reading
        with self.store.tx():
            if told:
                self._save(scope, told, kept, drafts)
            self.notes.mark_read(session.uuid, stretch)
        self.failures[EXTRACTOR] = 0

    async def _kept_near(self, session: Session, stretch: list[Message]) -> list[Note]:
        scope = self.scope(session)
        notes = self.notes.current(scope)
        if len(notes) <= KEPT_SHOWN:
            return notes
        said = [m.content for m in stretch]
        near = await self._nearest(scope, said, {n.id for n in notes}, KEPT_SHOWN)
        return [n for n in notes if n.id in near]

    def _save(
        self, scope: Scope, stretch: list[Message], kept: list[Note], drafts: list[extractor.Draft]
    ) -> None:
        """Keep the drafts that show their evidence. ``kept`` may have changed since the
        model saw it (the user can delete or correct a note at any moment)."""
        known = self.notes.all(scope)
        still = {n.id: n for n in known if n.current}
        keys = set()
        for d in drafts:
            found = extractor.locate(d, stretch)
            if found is None:
                log.info("note without evidence dropped")
                continue
            source, span = found
            if self.notes.repeats(known, d.text, source, span):
                continue
            old = None
            if d.replaces is not None and 1 <= d.replaces <= len(kept):
                old = still.pop(kept[d.replaces - 1].id, None)  # one successor each
                if old is not None and old.locked:
                    old = None  # the user's own wording stays
            note = self.notes.add(
                scope, d.text, source=source, quote=source.content[span[0] : span[1]], span=span,
                day=source.local_day, pinned=bool(old and old.pinned),
                replaces=old.id if old else None,
            )  # fmt: skip
            if note.key in keys:
                self.notes.delete(note.id)
            keys.add(note.key)

    @property
    def skipped(self) -> int:
        """Messages passed over because the extractor couldn't handle them."""
        return int(self.store.kv_get(SKIPPED_KEY) or 0)

    # ── what the user does to notes ─────────────────────────────────────────

    def notes_changed(self, session_id: int | None = None) -> None:
        """After an edit, a deletion…: search and the character's file follow."""
        self.index = VectorIndex()  # reloaded on next use
        self.index_soon()
        self.save_snapshot(session_id)

    def forget_session(self, session_id: int) -> None:
        """Drop in-memory state for a session whose notes are gone."""
        self._drop_pick(session_id)
        self.index = VectorIndex()

    def forget_all(self) -> None:
        """Every chat is being deleted."""
        for sid in list(self._picks):
            self._drop_pick(sid)
        self.index = VectorIndex()

    def seal(self, session: Session) -> None:
        """A private chat becomes an ordinary one: what was said in private stays so."""
        self.notes.seal(session.uuid, self.store.session_messages(session.id))

    def save_snapshot(self, session_id: int | None) -> None:
        """Refresh the character's notes.jsonl (its folder keeps what memory learned)."""
        lib = self.store.library
        s = self.store.get_session(session_id) if session_id else None
        char = self.store.get_character(s.character_id) if s else None
        if lib is None or char is None or s is None or s.private:
            return
        try:
            lib.write_memory(self.store, char)
        except OSError:
            log.exception("could not write the notes of %s", char.name)

    # ── running jobs ────────────────────────────────────────────────────────

    @property
    def interruptible(self) -> bool:
        """Whether a reply should stop the running job: only a model on this computer
        would slow it down. (Stopping an online one just pays for it twice.)"""
        spec = self.model_spec(EXTRACTOR)
        return self._running != "notes" or spec is None or self.is_local(spec)

    _running = ""  # kind of the job being run

    async def run_next(self) -> bool:
        """Run one queued job. Returns False when the queue is empty."""
        job = self.repo.next_job()
        if job is None:
            return False
        self._running = job.kind
        try:
            await self._run(job)
        except asyncio.CancelledError:
            self.repo.release_job(job.id)  # interrupted by the user: retry later, no penalty
            raise
        except (ProviderError, ValueError) as e:
            give_up = job.attempts + 1 >= MAX_ATTEMPTS or isinstance(e, MemoryUnavailable)
            delay = to_iso(utcnow() + timedelta(minutes=2 * (job.attempts + 1)))
            log.warning("memory job %s (%s) failed: %s", job.id, job.kind, e)
            why = str(e).split("\n")[0]
            self.repo.fail_job(job.id, why, delay, give_up)
            if job.kind == "notes":
                self._failed(EXTRACTOR, why)
                if give_up:  # nothing is lost: the messages stay unread
                    self._paused_until = utcnow() + RETRY_PAUSE
        except Exception as e:
            log.exception("memory job %s crashed", job.id)
            if job.kind == "index":
                self.semantic = "failed"
            self.repo.fail_job(job.id, f"{type(e).__name__}: {e}", None, True)
        else:
            self.repo.finish_job(job.id)
            if job.kind != "index":
                self.store.kv_set(LAST_OK_KEY, to_iso(utcnow()))  # older errors are stale
                self.save_snapshot(job.session_id)
            if job.kind == "notes":
                self.index_soon()
        finally:
            self._running = ""
        return True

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
        if job.kind == "notes":
            await self._write(job, session)
        elif job.kind == "segment":
            await self._segment(session, self.utility_ref(session))
        elif job.kind == "synopsis":
            await self._synopsis(session, self.utility_ref(session))

    async def _index(self) -> None:
        """Vectors for new notes (local model)."""
        if self.embedder is None:
            return
        if self.semantic in ("waiting", "failed"):
            self.semantic = "loading"
        if self.index.loaded_model != self.embedder.name:
            self.index.load(self.embedder.name, self.notes.vectors(self.embedder.name))
        batch = self.notes.without_vector(self.embedder.name, INDEX_BATCH)
        # an empty batch still loads the model, so the first search doesn't have to
        vectors = await self.embedder.embed([t[:2000] for _, t in batch] or ["ready"])
        for (note_id, _text), vec in zip(batch, vectors, strict=False):
            blob = to_blob(vec)
            self.notes.save_vector(note_id, self.embedder.name, blob)
            self.index.add(note_id, blob)
        self.semantic = "ready"
        if len(batch) >= INDEX_BATCH:
            self.repo.enqueue(None, "index", {"after": batch[-1][0]})  # more to do

    # ── the story so far (this chat's own older messages) ───────────────────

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

    async def _segment(self, session: Session, ref: ModelRef) -> None:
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
        text = await self._summarise(
            ref, tasks.segment_prompt(char, user, self._lines(session, chunk))
        )
        self.repo.add_summary(
            session.id, "segment", text, start_message_id=chunk[0].id, end_message_id=chunk[-1].id
        )
        if len(chunk) < len(pending):  # old chats: work through the backlog chunk by chunk
            self.repo.enqueue(session.id, "segment", {"after": chunk[-1].id})

    async def _synopsis(self, session: Session, ref: ModelRef) -> None:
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
        text = await self._summarise(
            ref, tasks.synopsis_prompt(char, user, prev_text, [s.content for s in newer])
        )
        start = previous[-1].start_message_id if previous else newer[0].start_message_id
        self.repo.add_summary(
            session.id, "synopsis", text, start_message_id=start,
            end_message_id=newer[-1].end_message_id,
        )  # fmt: skip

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


def _refused(m: Message) -> bool:
    return bool((m.meta or {}).get("refused"))


def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _tokens(msgs: Iterable[Message]) -> int:
    return sum(estimate_tokens(m.content) for m in msgs)
