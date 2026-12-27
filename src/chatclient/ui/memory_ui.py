"""Memory commands and the background worker (mixed into the REPL)."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from rich.table import Table
from rich.text import Text

from chatclient.core.chat import ChatError
from chatclient.memory.engine import EXTRACTOR, LAST_OK_KEY, OFF, SELECTOR
from chatclient.text import estimate_tokens

if TYPE_CHECKING:
    from chatclient.memory.engine import MemoryEngine
    from chatclient.memory.notes import Note
    from chatclient.ui.repl import Repl

log = logging.getLogger(__name__)

MEMORY_SUBCOMMANDS = (
    "list", "add", "show", "edit", "pin", "unpin", "delete", "restore", "selector", "extractor",
    "wait", "status", "run",
)  # fmt: skip
BY_NUMBER = ("show", "edit", "pin", "unpin", "delete", "rm", "forget", "restore")
WORKER_IDLE_SECONDS = 1.5


class MemoryCommands:
    # ── background worker ───────────────────────────────────────────────────

    def engine(self: Repl) -> MemoryEngine:
        if self.chat.memory is None:
            raise ChatError(self.t("memory_off"))
        return self.chat.memory

    async def memory_worker(self: Repl) -> None:
        """Runs queued memory jobs one at a time; none starts while a reply is streaming.
        A reply cancels a job on this computer's own model; it goes back to the queue."""
        engine = self.chat.memory
        if engine is None:
            return
        while self.running:
            await asyncio.sleep(WORKER_IDLE_SECONDS)
            if self.streaming:
                continue
            self.job_task = asyncio.ensure_future(engine.run_next())
            try:
                did = await self.job_task
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise  # the app is closing
                continue  # interrupted by a new reply
            except Exception:
                log.exception("memory worker error")
                did = False
            finally:
                self.job_task = None
            if did and self.panel is not None:
                self.panel.refresh()  # new memories
            if not did:
                await asyncio.sleep(3)

    def interrupt_memory_job(self: Repl) -> None:
        engine = self.chat.memory
        if engine is None or not engine.interruptible:
            return
        if self.job_task is not None and not self.job_task.done():
            self.job_task.cancel()

    # ── /memory ─────────────────────────────────────────────────────────────

    async def memory_command(self: Repl, arg: str) -> None:
        engine = self.engine()
        sub, _, rest = arg.strip().partition(" ")
        sub, rest = sub.lower(), rest.strip()
        session = self.chat.require_session()
        scope = engine.scope(session)
        if sub in BY_NUMBER:
            number, _, text = rest.partition(" ")
            if not number.lstrip("#").isdigit():
                raise ChatError(self.t("memory_id_usage", cmd=sub))
            note = engine.notes.get(scope, int(number.lstrip("#")))
            if note is None:
                raise ChatError(self.t("memory_not_found", id=number.lstrip("#")))
            self.change_note(engine, sub, note, text.strip())
            return
        match sub:
            case "" | "list":
                self.show_notes(engine.notes.listed(scope)[:30])
                self.warn_no_memory_model()
            case "add":
                if not rest:
                    raise ChatError(self.t("memory_add_usage"))
                note = engine.notes.add(scope, rest, day=engine.today().isoformat(), locked=True)
                engine.notes_changed(session.id)
                self.info(self.t("memory_added", id=note.id))
            case "selector" | "extractor":
                await self.memory_model(sub, rest)
            case "wait":
                if rest:
                    try:
                        seconds = float(rest.replace(",", ".").rstrip("s "))
                    except ValueError as e:
                        raise ChatError(self.t("memory_wait_usage")) from e
                    engine.set_wait(seconds)
                self.info(self.t("memory_wait" if engine.wait else "memory_no_wait", s=engine.wait))
            case "status":
                self.memory_status()
            case "run":
                if session.private:
                    raise ChatError(self.t("memory_private"))
                self.warn_no_memory_model()
                engine.leave(session)  # everything unread, however little
                self.info(self.t("memory_running"))
                n = await engine.run_all()
                self.info(self.t("memory_ran", n=n))
                if err := engine.repo.last_job_error(since=self.chat.store.kv_get(LAST_OK_KEY)):
                    self.warn(self.t("memory_last_error", error=err))
            case _:
                # "/memory <text>" searches
                self.show_notes(engine.notes.listed(scope, query=arg)[:30])

    def change_note(self: Repl, engine: MemoryEngine, sub: str, note: Note, text: str) -> None:
        match sub:
            case "show":
                self.show_note(note)
                return
            case "edit":
                if not text:
                    raise ChatError(self.t("memory_edit_usage"))
                engine.notes.edit(note.id, text)
                said = "memory_edited"
            case "pin" | "unpin":
                engine.notes.pin(note.id, sub == "pin")
                said = "memory_pinned" if sub == "pin" else "memory_unpinned"
            case "restore":
                engine.notes.restore(note.id)
                said = "memory_restored"
            case _:
                engine.notes.delete(note.id)
                said = "memory_deleted"
        session = self.chat.require_session()
        engine.notes_changed(session.id)
        self.info(self.t(said, id=note.id))

    async def memory_model(self: Repl, role: str, value: str) -> None:
        """/memory selector|extractor [provider:model | part of a name | off]"""
        engine = self.engine()
        if value.lower() in ("off", "none"):
            chosen: str | None = OFF
        else:
            chosen = await self.pick_model(
                self.t(f"pick_{role}"), value, engine.model_spec(role), off=self.t("pick_off")
            )
        if chosen is None:
            return
        engine.set_model(role, chosen)
        self.memory_warned = False
        self.show_memory_model(role)
        spec = engine.model_spec(role)
        if spec and role == EXTRACTOR and engine.is_local(spec):
            self.warn(self.t("memory_extractor_local"))

    def show_memory_model(self: Repl, role: str) -> None:
        spec = self.engine().model_spec(role)
        if spec is None:
            self.info(self.t(f"memory_{role}_off"))
        else:
            self.info(self.t(f"memory_{role}_set", model=spec))

    def warn_no_memory_model(self: Repl) -> None:
        if self.engine().model_spec(EXTRACTOR) is None:
            self.info(self.t("memory_extractor_off"))

    def show_notes(self: Repl, notes: list[Note]) -> None:
        if not notes:
            self.info(self.t("memory_none"))
            return
        table = Table(box=None, header_style=self.style("accent", "bold"), pad_edge=False)
        for col in ("#", "day", "", "note"):
            table.add_column(col, no_wrap=col != "note")
        for n in notes:
            if n.outdated:
                body = Text(f"{n.text} — {self.t('memory_outdated')}", style=self.style("dim"))
            else:
                body = Text(n.text, style=self.style("text"))
            mark = "◆" if n.pinned else ""
            table.add_row(str(n.id), Text(n.day or "", style=self.style("dim")), mark, body)
        self.console.print(table)
        self.info(self.t("memory_hint"))

    def show_note(self: Repl, note: Note) -> None:
        """A note with the words it was made from: why the character thinks so."""
        self.show_notes([note])
        if note.quote:
            char, user = self.engine().names(self.chat.require_session())
            who = user if note.said_by == "user" else char
            self.info(self.t("memory_quote", who=who, quote=" ".join(note.quote.split())))
        else:
            self.info(self.t("memory_by_hand"))
        if note.outdated:
            self.info(self.t("memory_replaced_by", id=note.replaced_by))

    def memory_status(self: Repl) -> None:
        engine = self.engine()
        s = self.chat.require_session()
        scope = engine.scope(s)
        stats = engine.repo.job_stats()
        self.info(
            self.t(
                "memory_status",
                notes=len(engine.notes.current(scope)),
                segments=len(engine.repo.summaries(s.id, "segment")),
                pending=stats.get("pending", 0) + stats.get("running", 0),
                failed=stats.get("failed", 0),
                scope=self.t("scope_character") if scope.across_chats else self.t("scope_session"),
            )
        )
        for role in (SELECTOR, EXTRACTOR):
            self.show_memory_model(role)
        self.info(self.t("memory_wait" if engine.wait else "memory_no_wait", s=engine.wait))
        if engine.skipped:
            self.warn(self.t("memory_skipped", n=engine.skipped))
        if any(engine.failures.values()):
            self.warn(self.t("memory_last_error", error=engine.last_failure))
        elif err := engine.repo.last_job_error(since=self.chat.store.kv_get(LAST_OK_KEY)):
            self.warn(self.t("memory_last_error", error=err))
        detail = engine.embedder.name if engine.embedder else ""
        state = self.t(f"semantic_{engine.semantic}")
        self.info(self.t("semantic_status", state=state, detail=detail))

    # ── /recall, /summary ───────────────────────────────────────────────────

    async def recall_command(self: Repl, text: str) -> None:
        if not text.strip():
            raise ChatError(self.t("recall_usage"))
        engine = self.engine()
        s = self.chat.refresh()
        if s.private:
            raise ChatError(self.t("memory_private"))
        if engine.model_spec(SELECTOR) is None:
            raise ChatError(self.t("memory_selector_off"))
        branch = self.chat.store.branch(s.head_message_id)
        self.show_notes(await engine.try_recall(s, text, branch))

    def prompt_command(self: Repl) -> None:
        """Show exactly what the model was sent for the last reply."""
        messages = self.chat.last_prompt()
        if not messages:
            self.info(self.t("prompt_none"))
            self.show_sent_notes()
            return
        for m in messages:
            self.heading(m.role)
            self.console.print(m.content, style=self.style("text"), markup=False)
        tokens = sum(estimate_tokens(m.content) for m in messages)
        self.info(self.t("prompt_size", n=len(messages), tokens=tokens))
        last = self.last_result
        if last is not None and last.message is not None:
            self.info(self.t("prompt_stats", stats=self.stats_line(last)))
        self.show_sent_notes()

    def show_sent_notes(self: Repl) -> None:
        """The numbers of the notes behind the last reply (kept with it in the chat)."""
        reply = self.chat.last_reply()
        notes = ((reply.meta or {}) if reply else {}).get("notes") or {}
        for kind, key in (("sent", "prompt_notes"), ("picked", "prompt_picked")):
            if ids := notes.get(kind):
                self.info(self.t(key, ids=" ".join(f"#{i}" for i in ids)))

    def summary_command(self: Repl) -> None:
        engine = self.engine()
        s = self.chat.require_session()
        synopsis = engine.repo.summaries(s.id, "synopsis")
        segments = engine.repo.summaries(s.id, "segment")
        if not synopsis and not segments:
            self.info(self.t("summary_none"))
            return
        if synopsis:
            self.heading(self.t("summary_story"))
            self.console.print(synopsis[-1].content, style=self.style("text"), markup=False)
        since = (synopsis[-1].end_message_id or 0) if synopsis else 0
        for seg in segments:
            if (seg.end_message_id or 0) > since:
                self.console.print(f"• {seg.content}", style=self.style("text"), markup=False)
