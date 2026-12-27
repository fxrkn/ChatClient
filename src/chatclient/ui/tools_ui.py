"""Everyday conversation tools: /edit, /continue, /ooc, /copy, /export, Ctrl+P."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from chatclient.char_builder import safe_filename
from chatclient.core.chat import ChatError
from chatclient.export import FORMATS, ExportMessage, render
from chatclient.i18n import COMMAND_DOCS
from chatclient.timeutil import from_iso, to_local
from chatclient.ui.clipboard import copy_text
from chatclient.ui.picker import PickItem


def open_in_file_manager(path: Path) -> None:
    """Explorer on Windows, Finder on macOS, the desktop's file manager on Linux."""
    try:
        if sys.platform == "win32":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", str(path)])
    except OSError:
        pass  # no file manager (a server, a container): the path was printed anyway


if TYPE_CHECKING:
    from chatclient.ui.repl import Repl


class ToolCommands:
    # ── /edit ───────────────────────────────────────────────────────────────

    async def edit_command(self: Repl, arg: str) -> None:
        try:
            if arg.strip().lower() in ("reply", "ai", "r"):
                msg = self.chat.last_reply()
                if msg is None:
                    raise ChatError(self.t("edit_no_reply"))
                text = await self.ask(self.t("edit_reply_q"), default=msg.content)
                if not text or text == msg.content.strip():
                    self.info(self.t("aborted"))
                    return
                new = self.chat.replace_reply(text)
                if self.panel is not None:
                    self.redraw_chat()
                else:
                    sys.stdout.write("\n")
                    self.write_messages([new])
                self.info(self.t("edit_reply_saved"))
                return
            msg = self.chat.last_user_message()
            if msg is None:
                raise ChatError(self.t("edit_no_message"))
            text = await self.ask(self.t("edit_q"), default=msg.content)
        except (KeyboardInterrupt, EOFError):
            self.info(self.t("aborted"))
            return
        if not text or text == msg.content.strip():
            self.info(self.t("aborted"))
            return
        if self.panel is not None:  # the new message in the old one's place
            ids = [m.id for m in self.chat.history()]
            self.redraw_chat(skip=len(ids) - ids.index(msg.id))
            with self.story():
                self.write_message(self.user_label(), self.theme.user, text)
        await self.reply(lambda r: self.chat.edit_and_resend(text, r))

    # ── /ooc ────────────────────────────────────────────────────────────────

    async def ooc_command(self: Repl, text: str) -> None:
        if not text.strip():
            raise ChatError(self.t("ooc_usage"))
        message = f"(OOC: {text.strip()})"
        if self.panel is not None:  # (in one column the typed line is there)
            with self.story():
                self.write_message(self.user_label(), self.theme.user, message)
        await self.reply(lambda r: self.chat.send(message, r))

    # ── /note ───────────────────────────────────────────────────────────────

    def note_command(self: Repl, arg: str) -> None:
        """Your own line, sent next to every message of this chat until you clear it."""
        arg = arg.strip()
        if not arg:
            note = self.chat.note()
            self.info(self.t("note_show", note=note) if note else self.t("note_none"))
        elif arg.lower() in ("off", "clear", "reset", "kapat", "sil"):
            self.chat.set_note(None)
            self.info(self.t("note_cleared"))
        else:
            self.chat.set_note(arg)
            self.info(self.t("note_set"))

    # ── /copy ───────────────────────────────────────────────────────────────

    def copy_command(self: Repl, arg: str) -> None:
        if arg.strip().lower() == "all":
            text = render("txt", *self._export_parts())
        else:
            msg = self.chat.last_reply()
            if msg is None:
                raise ChatError(self.t("edit_no_reply"))
            text = msg.content
        how = copy_text(text)
        self.info(self.t("copied" if how == "system" else "copied_terminal"))

    # ── /export ─────────────────────────────────────────────────────────────

    def _export_parts(self: Repl) -> tuple[str, str, list[ExportMessage]]:
        s = self.chat.require_session()
        msgs = self.chat.history()
        if not msgs:
            raise ChatError(self.t("export_empty"))
        you = self.user_label()
        items = []
        for m in msgs:
            when = to_local(from_iso(m.created_at), self.chat.store.tz).strftime("%Y-%m-%d %H:%M")
            name = you if m.role == "user" else self.assistant_label(m.model)
            items.append(ExportMessage(name, m.content, m.role == "user", when))
        title = s.title or self.t("untitled")
        subtitle = " · ".join(x for x in (s.model or "", f"{len(msgs)} messages") if x)
        return title, subtitle, items

    def export_command(self: Repl, arg: str) -> None:
        fmt = (arg.strip().lower() or "md").lstrip(".")
        if fmt == "markdown":
            fmt = "md"
        lib = self.chat.store.library
        if fmt == "all":
            self.export_all()
            return
        if fmt == "jsonl" and lib is not None:
            # the chat's own file: re-importable anywhere with /import
            s = self.chat.refresh()
            src = lib.chat_path(self.chat.store, s)
            if not src.is_file():
                raise ChatError(self.t("export_empty"))
            name = f"{safe_filename(s.title or 'chat')[:60]}-{date.today().isoformat()}.jsonl"
            path = self.paths.data_dir / "exports" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, path)
            self.info(self.t("exported", path=str(path)))
            return
        if fmt not in FORMATS:
            raise ChatError(self.t("export_usage", formats=", ".join([*FORMATS, "jsonl", "all"])))
        title, subtitle, items = self._export_parts()
        content = render(fmt, title, subtitle, items)
        name = f"{safe_filename(title)[:60]}-{date.today().isoformat()}.{fmt}"
        path = self.paths.data_dir / "exports" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        self.info(self.t("exported", path=str(path)))

    def export_all(self: Repl) -> None:
        """Every character, persona and chat in one file; /import reads it back."""
        store = self.chat.store
        if store.library is None:
            raise ChatError(self.t("export_empty"))
        persona = self.chat.default_persona()
        try:
            path = store.library.export_all(
                store, self.paths.data_dir / "exports", persona.uuid if persona else None
            )
        except OSError as e:
            raise ChatError(self.t("export_failed", error=str(e))) from e
        self.info(self.t("exported", path=str(path)))
        self.info(self.t("exported_all"))

    async def stop_background(self: Repl) -> None:
        """Before deleting: nothing may write to a chat or a folder that is going away."""
        jobs = [t for t in (self.pic_task, self.job_task) if t is not None and not t.done()]
        for task in jobs:
            task.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)

    async def delete_all(self: Repl, what: str) -> None:
        """/delete all | chats. Typed out to confirm: there is no way back."""
        everything, store = what == "all", self.chat.store
        phrase = f"delete {what}"
        chats = len(store.all_sessions())
        chars = len(store.all_characters())
        question = self.t(f"confirm_delete_{what}", chats=chats, chars=chars, phrase=phrase)
        try:
            answer = await self.ask(question)
        except (KeyboardInterrupt, EOFError):
            answer = ""
        if " ".join(answer.lower().split()) != phrase:
            self.info(self.t("aborted"))
            return
        await self.stop_background()
        left = self.chat.delete_all(characters=everything)
        self.last_result = None
        with contextlib.suppress(OSError):  # what was typed, for the ↑ key
            self.paths.history_file.write_text("", encoding="utf-8")
        self.reset_chat_area()  # the new chat can have the number of the old one
        self.print_session_header()
        self.info(self.t(f"deleted_{what}", chats=chats, chars=chars))
        if left:
            self.warn(self.t("delete_left", n=len(left), path=str(left[0])))

    def import_command(self: Repl, arg: str) -> None:
        """Anything exported before: a character package, a card, or a chat file."""
        if self.chat.store.library is None:
            raise ChatError(self.t("import_failed", error="no library"))
        self.import_char(arg)

    def open_command(self: Repl, arg: str) -> None:
        """Show a folder in the file manager: data, characters, personas, chats,
        exports, or a character by name (default: the current character)."""
        lib = self.chat.store.library
        root = self.paths.data_dir
        what = arg.strip()
        folders = {
            "data": root,
            "characters": root / "characters",
            "personas": root / "personas",
            "plain-chats": root / "plain-chats",
            "chats": root / "plain-chats",
            "exports": root / "exports",
        }
        if what.lower() in folders:
            target = folders[what.lower()]
        elif what.lower() == "character" and self.chat.character() is not None:
            char = self.chat.character()  # the documented "/open character": the current one
            target = root if lib is None else lib.folder(char)
        else:
            char = self.require_char(what) if what else self.chat.character()
            target = root if char is None or lib is None else lib.folder(char)
        target.mkdir(parents=True, exist_ok=True)
        self.info(str(target))
        open_in_file_manager(target)

    # ── content, privacy, declined replies ──────────────────────────────────

    def private_command(self: Repl, arg: str) -> None:
        value = arg.strip().lower()
        if value in ("", "on", "off"):
            if value == "":
                value = "off" if self.chat.require_session().private else "on"
            self.chat.set_private(value == "on")
            self.info(self.t("private_on" if value == "on" else "private_off"))
            return
        raise ChatError("/private [on|off]")

    def content_command(self: Repl, arg: str) -> None:
        value = arg.strip().lower()
        if value:
            self.chat.set_content_mode(value)
        char = self.chat.character()
        if char is not None:
            self.info(self.t("content_mode_char", mode=self.chat.content_mode(), name=char.name))
        else:
            self.info(self.t("content_mode", mode=self.chat.content_mode()))

    def utility_command(self: Repl, arg: str) -> None:
        """/utility [provider:model | chat | reset]: the model for summaries and other small jobs."""
        value = arg.strip()
        if value.lower() in ("reset", "default", "off", "none"):
            self.chat.set_utility_model(None)
        elif value.lower() == "chat":
            self.chat.set_utility_model("chat")
        elif value:
            self.chat.set_utility_model(value)
        current = self.chat.utility_model()
        chat_model = self.chat.require_session().model
        if current and current != chat_model:
            self.info(self.t("utility_set", model=current))
        else:
            self.info(self.t("utility_chat", model=chat_model or "-"))

    # ── Ctrl+P command palette ──────────────────────────────────────────────

    async def palette(self: Repl) -> str | None:
        """Pick a command; returns text to prefill (commands needing arguments) or None.
        Commands without arguments run straight away."""
        items = [PickItem(doc, doc.usage, doc.text) for doc in COMMAND_DOCS]
        doc = await self.pick(self.t("palette_title"), items)
        if doc is None:
            return None
        if doc.args:
            return doc.command + " "
        await self.run_command(doc.command)
        return None
