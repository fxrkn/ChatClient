"""Memory commands and the background worker (mixed into the REPL)."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import TYPE_CHECKING

from rich.table import Table
from rich.text import Text

from chatclient.core.chat import ChatError
from chatclient.memory.engine import LAST_OK_KEY
from chatclient.text import estimate_tokens

if TYPE_CHECKING:
    from chatclient.memory.engine import MemoryEngine
    from chatclient.ui.repl import Repl

log = logging.getLogger(__name__)

MEMORY_SUBCOMMANDS = ("list", "add", "pin", "unpin", "delete", "conflicts", "status", "run")
WORKER_IDLE_SECONDS = 1.5


class MemoryCommands:
    # ── background worker ───────────────────────────────────────────────────

    def engine(self: Repl) -> MemoryEngine:
        if self.chat.memory is None:
            raise ChatError(self.t("memory_off"))
        return self.chat.memory

    async def memory_worker(self: Repl) -> None:
        """Runs queued memory jobs one at a time while no reply is streaming.
        A reply starting cancels the current job; it goes back to the queue."""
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
                self.panel.refresh()  # new memories, a new scene
            if not did:
                await asyncio.sleep(3)

    def interrupt_memory_job(self: Repl) -> None:
        if self.job_task is not None and not self.job_task.done():
            self.job_task.cancel()

    # ── /memory ─────────────────────────────────────────────────────────────

    async def memory_command(self: Repl, arg: str) -> None:
        engine = self.engine()
        sub, _, rest = arg.strip().partition(" ")
        rest = rest.strip()
        scope = engine.scope(self.chat.require_session())
        match sub.lower():
            case "" | "list":
                self.show_memories(engine.repo.list_memories(scope, 30))
            case "add":
                if not rest:
                    raise ChatError(self.t("memory_add_usage"))
                m = engine.repo.add_memory(
                    scope, rest, kind="fact", importance=0.8, pinned=False,
                    day=engine.today().isoformat(),
                )  # fmt: skip
                if engine.embedder is not None:
                    engine.repo.enqueue(None, "index")
                engine.save_snapshot(scope.session_id)
                self.info(self.t("memory_added", id=m.id))
            case "pin" | "unpin":
                if not rest.lstrip("#").isdigit():
                    raise ChatError(self.t("memory_id_usage", cmd=sub))
                if not engine.repo.set_pinned(int(rest.lstrip("#")), sub == "pin"):
                    raise ChatError(self.t("memory_not_found", id=rest))
                engine.save_snapshot(scope.session_id)
                self.info(self.t("memory_pinned" if sub == "pin" else "memory_unpinned", id=rest))
            case "delete" | "rm" | "forget":
                if not rest.lstrip("#").isdigit():
                    raise ChatError(self.t("memory_id_usage", cmd=sub))
                if not engine.repo.delete_memory(int(rest.lstrip("#"))):
                    raise ChatError(self.t("memory_not_found", id=rest))
                engine.save_snapshot(scope.session_id)
                self.info(self.t("memory_deleted", id=rest))
            case "status":
                self.memory_status()
            case "conflicts" | "conflict":
                self.show_conflicts()
            case "run":
                self.info(self.t("memory_running"))
                n = await engine.run_all()
                self.info(self.t("memory_ran", n=n))
                if err := engine.repo.last_job_error(since=self.chat.store.kv_get(LAST_OK_KEY)):
                    self.warn(self.t("memory_last_error", error=err))
            case _:
                # "/memory <text>" searches
                self.show_memories(engine.repo.list_memories(scope, 30, query=arg))

    def show_memories(self: Repl, memories: list) -> None:
        if not memories:
            self.info(self.t("memory_none"))
            return
        table = Table(box=None, header_style=self.style("accent", "bold"), pad_edge=False)
        for col in ("#", "day", "", "memory"):
            table.add_column(col, no_wrap=col != "memory")
        for m in memories:
            mark = "◆" if m.pinned else ("★" if m.importance >= 0.8 else "")
            where = f" ({m.place})" if m.place else ""
            if m.outdated:
                body = Text(f"{m.content} — {self.t('memory_outdated')}", style=self.style("dim"))
            elif m.kind == "insight":
                body = Text(m.content, style=self.style("action", "italic"))
            else:
                body = Text(m.content + where, style=self.style("text"))
            table.add_row(str(m.id), Text(m.day or "", style=self.style("dim")), mark, body)
        self.console.print(table)
        self.info(self.t("memory_hint"))

    def show_conflicts(self: Repl) -> None:
        conflicts = self.engine().repo.conflicts(self.chat.require_session().id, status=None)
        if not conflicts:
            self.info(self.t("conflicts_none"))
            return
        for c in conflicts:
            self.console.print(
                f"  {c.old.day or ''}  {c.old.content}", style=self.style("dim"), markup=False
            )
            self.console.print(
                f"  → {c.new.day or ''}  {c.new.content}", style=self.style("warn"), markup=False
            )

    def memory_status(self: Repl) -> None:
        engine = self.engine()
        s = self.chat.require_session()
        scope = engine.scope(s)
        stats = engine.repo.job_stats()
        segments = len(engine.repo.summaries(s.id, "segment"))
        days = len(engine.repo.summaries(s.id, "day"))
        self.info(
            self.t(
                "memory_status",
                memories=engine.repo.count_memories(scope),
                segments=segments,
                days=days,
                pending=stats.get("pending", 0) + stats.get("running", 0),
                failed=stats.get("failed", 0),
                scope=self.t("scope_character") if scope.character_id else self.t("scope_session"),
            )
        )
        if err := engine.repo.last_job_error(since=self.chat.store.kv_get(LAST_OK_KEY)):
            self.warn(self.t("memory_last_error", error=err))
        sem = engine.semantic
        detail = engine.embedder.name if engine.embedder else ""
        if sem == "ready" and engine.embedder:
            waiting = engine.repo.count_unindexed(engine.embedder.name)
            if waiting:
                detail += " · " + self.t("semantic_waiting_n", n=waiting)
        self.info(self.t("semantic_status", state=self.t(f"semantic_{sem}"), detail=detail))

    # ── /recall, /scene, /summary, /day ─────────────────────────────────────

    async def recall_command(self: Repl, text: str) -> None:
        if not text.strip():
            raise ChatError(self.t("recall_usage"))
        engine = self.engine()
        s = self.chat.refresh()
        branch = self.chat.store.branch(s.head_message_id) if s.head_message_id else []
        cands = await engine.candidates(s, text, branch, visible=set())
        rec = engine._select(s, cands)  # what a message like this would bring into the turn
        for d in rec.days:
            self.heading(d.day or "")
            self.console.print(d.content, style=self.style("text"), markup=False)
        if rec.memories:
            self.show_memories(rec.memories)
        for msg in rec.quotes:
            who = self.user_label() if msg.role == "user" else self.assistant_label(msg.model)
            text_ = " ".join(msg.content.split())
            self.console.print(
                f'  [{msg.local_day}] {who}: "{text_[:200]}{"…" if len(text_) > 200 else ""}"',
                style=self.style("dim"),
                markup=False,
            )
        if not rec.count:
            self.info(self.t("memory_none"))

    def scene_command(self: Repl, arg: str) -> None:
        engine = self.engine()
        s = self.chat.refresh()  # updated in the background
        if arg.strip().lower() == "clear":
            engine.repo.set_scene(s.id, {})
            self.chat.refresh()
            self.info(self.t("scene_cleared"))
            return
        if not s.scene:
            self.info(self.t("scene_none"))
            return
        for key, value in s.scene.items():
            shown = "; ".join(value) if isinstance(value, list) else str(value)
            self.console.print(f"  {key:<13} {shown}", style=self.style("text"), markup=False)

    def prompt_command(self: Repl) -> None:
        """Show exactly what the model was sent for the last reply."""
        messages = self.chat.last_prompt()
        if not messages:
            self.info(self.t("prompt_none"))
            return
        for m in messages:
            self.heading(m.role)
            self.console.print(m.content, style=self.style("text"), markup=False)
        tokens = sum(estimate_tokens(m.content) for m in messages)
        self.info(self.t("prompt_size", n=len(messages), tokens=tokens))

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

    async def day_command(self: Repl, arg: str) -> None:
        engine = self.engine()
        s = self.chat.require_session()
        if arg.strip():
            days = await engine.resolve_dates(s, arg)  # the model reads "dün", "12 Ekim"…
        else:
            days = [(engine.today() - timedelta(days=1)).isoformat()]
        if not days:
            raise ChatError(self.t("day_usage"))
        digests = engine.repo.day_summaries(engine.scope(s), days)
        if not digests:
            self.info(self.t("day_none", days=", ".join(days[:3]) + ("…" if len(days) > 3 else "")))
            return
        for d in digests:
            self.heading(d.day or "")
            self.console.print(d.content, style=self.style("text"), markup=False)
