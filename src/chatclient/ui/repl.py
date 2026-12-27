"""Single-line REPL front end (prompt_toolkit for input, Rich for tables)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shlex
import signal
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any

from prompt_toolkit import PromptSession
from prompt_toolkit.application.current import get_app
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import HTML, FormattedText
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.table import Table

from chatclient import __version__
from chatclient.characters import card_color
from chatclient.core.chat import PARAM_TYPES, ChatError, ChatService, TurnResult
from chatclient.core.free_models import (
    ProbeResult,
    drop_working,
    find_openrouter,
    find_working,
    free_candidates,
    is_free_model,
    load_working,
    save_working,
)
from chatclient.export import FORMATS
from chatclient.i18n import COMMAND_DOCS, Translator, help_text
from chatclient.paths import AppPaths
from chatclient.providers.base import ProviderError, StreamEvent
from chatclient.theme import (
    PRESETS,
    Theme,
    ansi,
    character_color,
    ptk_color,
    resolve_theme,
    rich_style,
)
from chatclient.ui.characters_ui import CHAR_SUBCOMMANDS, CharacterCommands
from chatclient.ui.home_ui import HomeScreen
from chatclient.ui.images_ui import PIC_SUBCOMMANDS, ImageCommands
from chatclient.ui.keys_ui import KEY_SUBCOMMANDS, KeyCommands
from chatclient.ui.memory_ui import MEMORY_SUBCOMMANDS, MemoryCommands
from chatclient.ui.picker import PickItem, matching, pick
from chatclient.ui.reader import is_long, read
from chatclient.ui.render import BOLD, RESET, StreamWriter, reading_width
from chatclient.ui.setup_ui import SetupCommands
from chatclient.ui.tools_ui import ToolCommands

if TYPE_CHECKING:
    from chatclient.ui.panel import PanelView

log = logging.getLogger(__name__)

THEME_KEY = "ui_theme"
LAYOUT_KEY = "ui_layout"
PANEL_WIDTH_KEY = "ui_panel_width"
LAYOUTS = ("inline", "panel")
INDENT = "  "
CLEAR_LINE = "\x1b[2K"
PALETTE = "\x00palette"  # returned by the prompt when Ctrl+P is pressed

# Commands that only show something and never ask: in one column, a long answer opens on
# a page of its own. (The panel layout does this with every command.) True: only without
# an argument.
READ_ONLY = {
    "/help": False, "/?": False, "/prompt": False, "/summary": False, "/recall": False,
    "/search": False, "/models": False, "/providers": False, "/config": False,
    "/memory": True, "/mem": True, "/set": True, "/system": True, "/theme": True,
}  # fmt: skip

# Top-level commands for Tab completion, in the same order as /help.
COMMANDS = list(dict.fromkeys(doc.command.split()[0] for doc in COMMAND_DOCS))


class SlashCompleter(Completer):
    def __init__(
        self,
        models: Callable[[], list[str]],
        chars: Callable[[], list[str]],
        providers: Callable[[], list[str]] = list,
    ):
        self.models = models
        self.chars = chars
        self.providers = providers

    def get_completions(self, document: Document, event: CompleteEvent) -> Iterable[Completion]:
        text = document.text_before_cursor
        if not text.startswith("/"):
            return
        if " " not in text:
            for cmd in COMMANDS:
                if cmd.startswith(text):
                    yield Completion(cmd, start_position=-len(text))
            return
        cmd, _, arg = text.partition(" ")
        if cmd == "/model":
            for m in self.models():
                if m.startswith(arg):
                    yield Completion(m, start_position=-len(arg))
        elif cmd in ("/delete", "/export"):
            for s in ("all", "chats") if cmd == "/delete" else (*FORMATS, "jsonl", "all"):
                if s.startswith(arg):
                    yield Completion(s, start_position=-len(arg))
        elif cmd == "/set" and " " not in arg:
            for p in PARAM_TYPES:
                if p.startswith(arg):
                    yield Completion(p, start_position=-len(arg))
        elif cmd in ("/new", "/chats"):
            for n in self.chars():
                if n.lower().startswith(arg.lower()):
                    yield Completion(n, start_position=-len(arg))
        elif cmd == "/char":
            sub, space, name = arg.partition(" ")
            if not space:
                for s in CHAR_SUBCOMMANDS:
                    if s.startswith(sub):
                        yield Completion(s, start_position=-len(sub))
            elif sub == "ai":
                for f in ("first_mes", "mes_example", "description"):
                    if f.startswith(name):
                        yield Completion(f, start_position=-len(name))
            elif sub in ("show", "edit", "delete", "export"):
                low = name.lower()
                for n in self.chars():
                    if n.lower().startswith(low):
                        yield Completion(n, start_position=-len(name))
        elif cmd == "/key":
            sub, space, name = arg.partition(" ")
            if not space:
                for s in KEY_SUBCOMMANDS:
                    if s.startswith(sub):
                        yield Completion(s, start_position=-len(sub))
            elif sub in ("set", "remove"):
                for n in self.providers():
                    if n.startswith(name):
                        yield Completion(n, start_position=-len(name))
        elif cmd in ("/pic", "/picture") and " " not in arg:
            for s in PIC_SUBCOMMANDS:
                if s.startswith(arg):
                    yield Completion(s, start_position=-len(arg))
        elif cmd in ("/memory", "/mem") and " " not in arg:
            for s in MEMORY_SUBCOMMANDS:
                if s.startswith(arg):
                    yield Completion(s, start_position=-len(arg))
        elif cmd == "/persona" and " " not in arg:
            for s in ("set", "clear"):
                if s.startswith(arg):
                    yield Completion(s, start_position=-len(arg))


class Repl(
    CharacterCommands,
    KeyCommands,
    ToolCommands,
    SetupCommands,
    MemoryCommands,
    ImageCommands,
    HomeScreen,
):
    def __init__(
        self,
        chat: ChatService,
        t: Translator,
        paths: AppPaths,
        home: bool = False,
    ):
        self.chat = chat
        self.t = t
        self.paths = paths
        self.console = Console(highlight=False)
        self.known_models: list[str] = []
        self.models_loaded = False  # known_models has every provider's
        self.running = True
        self.home = home  # show the home screen next, before the open chat
        self.at_home = False  # a command typed there is running: no chat is on screen
        self.last_result: TurnResult | None = None
        self.memory_warned = False
        self.warned = False  # a warning or an error was printed (see PanelView.aside)
        self._bar: tuple[Any, str] = (None, "")
        self.pic_task: asyncio.Task[None] | None = None  # /pic drawing in the background
        self.streaming = False  # a reply is being generated (no memory job starts)
        self.job_task: asyncio.Future[bool] | None = None
        self.ui = chat.config.ui
        self.theme: Theme = self.load_theme()
        self.prompt_session: PromptSession[str] | None = None
        self.panel: PanelView | None = None  # the panel layout, while it is on screen
        self.layout_changed = False  # /layout: leave the current layout for the other
        self.stream_task: asyncio.Future[None] | None = None  # the reply being written

    # ── theme ───────────────────────────────────────────────────────────────

    def load_theme(self) -> Theme:
        name = self.chat.store.kv_get(THEME_KEY) or self.ui.theme
        return resolve_theme(name, self.ui.colors)

    def style(self, key: str, extra: str = "") -> str:
        return rich_style(getattr(self.theme, key), extra)

    def ptk_style(self) -> Style:
        th = self.theme
        bar = (
            f"noreverse {ptk_color(th.bar_bg, bg=True)} {ptk_color(th.bar_fg)}"
            if th.bar_bg != "default"
            else ptk_color(th.bar_fg)
        )
        return Style.from_dict(
            {
                "bottom-toolbar": bar,
                "accent": f"{ptk_color(th.accent)} bold",
                "prompt-arrow": f"{ptk_color(th.accent)} bold",
                "completion-menu.completion": f"{ptk_color(th.bar_bg, bg=True)} {ptk_color(th.text)}",
                "completion-menu.completion.current": "reverse",
                "picker.title": f"{ptk_color(th.accent)} bold",
                "picker.item": ptk_color(th.text),
                "picker.selected": f"{ptk_color(th.accent)} bold",
                "picker.hint": ptk_color(th.dim),
                "note": ptk_color(th.dim),
                "panel": ptk_color(th.text),
                "panel.dim": ptk_color(th.dim),
                "panel.border": ptk_color(th.dim),
            }
        )

    def apply_theme(self) -> None:
        self.theme = self.load_theme()
        if self.prompt_session is not None:
            self.prompt_session.style = self.ptk_style()
        if self.panel is not None:
            self.panel.app.style = self.ptk_style()

    # ── layout ──────────────────────────────────────────────────────────────

    def layout(self) -> str:
        """/layout (saved in the app) wins over [ui] layout."""
        saved = self.chat.store.kv_get(LAYOUT_KEY)
        return saved if saved in LAYOUTS else self.ui.layout

    def panel_width(self) -> int:
        """/layout width (saved in the app) wins over [ui] panel_width."""
        saved = self.chat.store.kv_get(PANEL_WIDTH_KEY)
        return int(saved) if saved and saved.isdigit() else self.ui.panel_width

    def set_panel_width(self, width: int) -> None:
        self.chat.store.kv_set(PANEL_WIDTH_KEY, str(width))

    def layout_command(self, arg: str) -> None:
        value = arg.strip().lower()
        if not value:
            self.info(self.t("layout_current", layout=self.layout()))
            return
        if value.split()[0] == "width":
            self.width_command(value.split()[1:])
            return
        if value not in LAYOUTS:
            raise ChatError("/layout inline|panel|width <n>")
        self.chat.store.kv_set(LAYOUT_KEY, value)
        if value != ("panel" if self.panel is not None else "inline"):
            self.layout_changed = True  # the main loop switches after this command
        self.info(self.t("layout_set", layout=value))

    def width_command(self, args: list[str]) -> None:
        """/layout width [n]: the side panel's width in columns (a drag or Alt+, Alt+. too)."""
        if not args:
            self.info(self.t("panel_width_current", n=self.panel_width()))
            return
        if len(args) > 1 or not args[0].isdigit():
            raise ChatError(self.t("panel_width_usage"))
        if self.panel is not None:
            self.panel.resize(int(args[0]))  # clamped to what fits; saved
            self.info(self.t("panel_width_set", n=self.panel.side_width()))
        else:  # the other layout: saved now, clamped to the screen when the panel opens
            from chatclient.ui.panel import MIN_SIDE_WIDTH

            self.set_panel_width(max(MIN_SIDE_WIDTH, int(args[0])))
            self.info(self.t("panel_width_set", n=self.panel_width()))

    def text_width(self) -> int:
        """How wide replies are written: the reading width, inside the chat column."""
        if self.panel is not None:
            return max(20, min(self.ui.max_width, self.panel.chat_width() - 1))
        return reading_width(self.ui.max_width)

    # ── output helpers ──────────────────────────────────────────────────────

    def info(self, text: str) -> None:
        self.console.print(text, style=self.style("dim"), markup=False)

    def warn(self, text: str) -> None:
        self.warned = True
        self.console.print(text, style=self.style("warn"), markup=False)

    def error(self, text: str) -> None:
        self.warned = True
        self.console.print(text, style=self.style("error"), markup=False)

    def heading(self, text: str) -> None:
        self.console.print(text, style=self.style("accent", "bold"), markup=False)

    @contextlib.contextmanager
    def story(self) -> Iterator[None]:
        """In the panel layout, what a command prints is kept out of the chat area; what is
        printed in here is part of the story and goes there."""
        if self.panel is None:
            yield
            return
        before, sys.stdout = sys.stdout, self.panel.log  # type: ignore[assignment]
        try:
            yield
        finally:
            sys.stdout = before

    def write_message(self, label: str, label_color: str, content: str, mark: str = "") -> None:
        """A finished message: name on its own line, indented body, blank line after.
        ``mark``: which version of the reply it is."""
        out = sys.stdout
        out.write(f"{BOLD}{ansi(label_color)}{label}{RESET}{self.marked(mark)}\n")
        w = self.writer(out, outside=content.lstrip().lower().startswith("(ooc"))
        w.write(content)
        w.finish()
        out.write("\n\n")
        out.flush()

    def marked(self, mark: str) -> str:
        return f"  {ansi(self.theme.dim)}{mark}{RESET}" if mark else ""

    def writer(self, out: Any, outside: bool = False) -> StreamWriter:
        """``outside``: said outside the story (OOC), so it steps back."""
        th = self.theme
        if outside:
            dim = ansi(th.dim)
            return StreamWriter(
                out, width=self.text_width(), margin=0, indent=INDENT, base=dim, action=dim
            )
        return StreamWriter(
            out,
            width=self.text_width(),
            margin=0,
            indent=INDENT,
            base=ansi(th.text),
            action=ansi(th.action),
            style_actions=self.ui.style_actions,
            speech=ansi(th.speech) if self.ui.style_speech else "",
        )

    def assistant_label(self, model: str | None) -> str:
        char = self.chat.character()
        if char is not None:
            return char.name
        return (model or "AI").split(":", 1)[-1].split("/")[-1]

    def assistant_color(self) -> str:
        """The current character's own colour (or a stable automatic one), else the accent."""
        char = self.chat.character()
        if char is None or not self.ui.character_colors:
            return self.theme.accent
        return character_color(char.name, self.theme, card_color(char.card))

    async def pick(
        self, title: str, items: list[PickItem], current: Any = None, typed: str = ""
    ) -> Any:
        if self.panel is not None:
            return await self.panel.pick(title, items, current, typed)
        return await pick(
            title, items, current=current, footer=self.t("picker_footer"),
            style=self.ptk_style(), typed=typed,
        )  # fmt: skip

    def user_label(self) -> str:
        persona = self.chat.persona()
        return persona.name if persona else self.t("you")

    def note_line(self) -> str:
        """The active /note, as shown above the bar; "" without one."""
        note = self.chat.note() if self.chat.session is not None else ""
        if not note:
            return ""
        line = self.t("note_line", note=" ".join(note.split()))
        room = max(20, get_app().output.get_size().columns - 3)
        return line if len(line) <= room else line[: room - 1] + "…"

    def toolbar(self) -> HTML:
        """Under the input line in one column: the active note, then the bar."""
        note = self.note_line()
        return HTML((f" <note>{_esc(note)}</note>\n" if note else "") + self.bar())

    def reply_facts(self) -> str:
        """How many notes went with the last reply, and how full the prompt was."""
        s = self.chat.session
        key = (s.id, s.head_message_id) if s else None
        if self._bar[0] != key:  # (the bar is drawn all the time; the database isn't asked)
            reply = self.chat.last_reply()
            meta = (reply.meta or {}) if reply else {}
            notes = len({i for ids in (meta.get("notes") or {}).values() for i in ids})
            parts = [self.t("bar_notes" if notes != 1 else "bar_note", n=notes)] if notes else []
            if full := meta.get("full"):
                parts.append(self.t("bar_full", n=full))
            self._bar = (key, "".join(f"  ·  {p}" for p in parts))
        return self._bar[1]

    def bar(self) -> str:
        s = self.chat.session
        if s is None:
            return ""
        title = s.title or self.t("untitled")
        model = (s.model or "—").partition(":")[2].split("/")[-1] or "—"
        color = self.assistant_color() if s.character_id else self.theme.accent
        name = (
            f'<style fg="{color}"><b>{_esc(title)}</b></style>'
            if color != "default"
            else f"<b>{_esc(title)}</b>"
        )
        return f" {name}  ·  {_esc(model)}{self.reply_facts()}  ·  /help "

    # ── main loop ───────────────────────────────────────────────────────────

    def banner(self) -> None:
        if self.ui.clear_on_start and self.panel is None:
            self.console.clear()
        self.heading(f"ChatClient {__version__}")
        self.info(self.t("welcome"))
        self.console.print("─" * self.text_width(), style=self.style("dim"), markup=False)

    async def intro(self, startup_notes: list[str] | None) -> None:
        """What is shown when a layout opens: everything at start-up, the recent
        conversation after a switch."""
        if startup_notes is None:
            self.print_session_header()
            return
        self.banner()
        for note in startup_notes:
            self.info(note)
        self.print_session_header()
        if self.chat.require_session().model is None:
            self.warn(self.t("no_model"))
        if self.needs_setup():
            await self.setup_wizard()
        elif self.load_draft():
            self.info(self.t("draft_restored"))

    def completer(self) -> SlashCompleter:
        return SlashCompleter(lambda: self.known_models, self.char_names, self.key_providers)

    async def run(self, startup_notes: list[str]) -> None:
        worker = asyncio.ensure_future(self.memory_worker()) if self.chat.memory else None
        notes: list[str] | None = startup_notes
        try:
            while self.running:
                if self.home and self.panel_possible() and not self.needs_setup():
                    try:
                        await self.home_screen()
                    except Exception:  # the screen can't do it: straight to the latest chat
                        log.exception("home screen failed")
                self.home = self.layout_changed = False
                if not self.running:
                    break
                if self.layout() == "panel" and self.panel_possible():
                    try:
                        await self.run_panel(notes)
                    except Exception as e:  # the screen can't do it: carry on in one column
                        log.exception("panel layout failed")
                        self.chat.store.kv_set(LAYOUT_KEY, "inline")
                        self.warn(self.t("layout_failed", error=f"{type(e).__name__}: {e}"))
                        self.layout_changed = False
                        await self.run_inline(notes)
                else:
                    await self.run_inline(notes)
                notes = None
        finally:
            if worker is not None:
                worker.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await worker

    def panel_possible(self) -> bool:
        """A full screen (the panel, the home screen) needs a real terminal (not a pipe)."""
        return sys.stdout.isatty() and sys.stdin.isatty()

    async def run_panel(self, notes: list[str] | None) -> None:
        """Full screen: the chat on the left, the character on the right."""
        from chatclient.ui.panel import PanelView

        view = PanelView(self, self.completer())  # built before stdout is redirected
        view.input.text = self.load_draft()

        def typed(buf: Any) -> None:
            if view.question or view._password:  # an answer (a key!) is not a draft
                return
            self.save_draft(buf.text)

        view.input.on_text_changed += typed
        real_stdout = sys.stdout

        async def opening() -> None:
            view.refresh()
            await self.intro(notes)

        try:
            self.panel = view
            sys.stdout = view.log  # type: ignore[assignment]
            self.console.width = view.chat_width()
            view.busy = asyncio.ensure_future(view._run(opening()))
            await view.app.run_async()
        finally:
            if view.is_busy():
                view.busy.cancel()  # type: ignore[union-attr]
                with contextlib.suppress(BaseException):
                    await view.busy  # type: ignore[misc]
            sys.stdout = real_stdout
            self.panel = None
            self.console.width = None  # type: ignore[assignment]  # back to the terminal's
        if self.layout_changed:
            self.console.clear()

    async def run_inline(self, notes: list[str] | None) -> None:
        """One column, like a normal terminal program."""
        if notes is None:
            self.console.clear()
        kb = KeyBindings()

        @kb.add("enter")
        def _submit(event: Any) -> None:
            event.current_buffer.validate_and_handle()

        @kb.add("escape", "enter")
        def _newline(event: Any) -> None:
            event.current_buffer.insert_text("\n")

        empty = Condition(lambda: not get_app().current_buffer.text)

        # Browse the versions of the last reply (from /regen) with Alt/Ctrl + ←/→,
        # when nothing has been typed yet.
        @kb.add("escape", "left", filter=empty)
        @kb.add("c-left", filter=empty)
        def _prev(event: Any) -> None:
            event.app.exit(result="/prev")

        @kb.add("escape", "right", filter=empty)
        @kb.add("c-right", filter=empty)
        def _next(event: Any) -> None:
            event.app.exit(result="/next")

        @kb.add("c-p")
        def _palette(event: Any) -> None:
            event.app.exit(result=PALETTE)

        session: PromptSession[str] = PromptSession(
            history=FileHistory(str(self.paths.history_file)),
            completer=self.completer(),
            complete_while_typing=True,
            key_bindings=kb,
            multiline=True,
            bottom_toolbar=self.toolbar,
            prompt_continuation=lambda width, line_no, wrap: "  ",
            style=self.ptk_style(),
        )
        self.prompt_session = session
        # Unsent text is kept per session, so closing the app doesn't lose it.
        session.default_buffer.on_text_changed += lambda buf: self.save_draft(buf.text)
        await self.intro(notes)
        await self.main_loop(session)

    async def main_loop(self, session: PromptSession[str]) -> None:
        prompt = FormattedText([("class:prompt-arrow", "› ")])
        prefill = ""
        while self.running and not self.layout_changed:
            try:
                line = await session.prompt_async(prompt, default=prefill or self.load_draft())
            except KeyboardInterrupt:
                self.save_draft("")  # Ctrl+C discards what was typed
                self.info(self.t("ctrl_c_hint"))
                continue
            except EOFError:
                self.running = False  # or run() would open the layout again
                break
            prefill = ""
            if line == PALETTE:
                # The typed text stays saved as the draft, so cancelling the palette
                # brings it back; a command needing arguments replaces it.
                try:
                    prefill = await self.palette() or ""
                except ChatError as e:
                    self.warn(str(e))
                continue
            await self.process_line(line)

    async def process_line(self, line: str) -> None:
        """One line typed by the user: a command, or a message for the character."""
        self.save_draft("")
        line = line.strip()
        if not line:
            return
        if line.startswith("/"):
            await self.run_command(line)
        else:
            if self.panel is not None:  # inline keeps the typed line; the panel does not
                self.write_message(self.user_label(), self.theme.user, line)
            await self.attempt(self.reply(lambda r, text=line: self.chat.send(text, r)))

    async def run_command(self, line: str) -> None:
        """A command's output is not the story: the panel shows it beside the chat (see
        PanelView.aside); in one column a long one opens on a page."""
        if self.panel is not None:
            with self.panel.aside(line):
                await self.attempt(self.handle_command(line))
        elif self.can_page() and self.only_reads(line):
            await self.read_command(line)
        else:
            await self.attempt(self.handle_command(line))

    def can_page(self) -> bool:
        return sys.stdout.isatty() and sys.stdin.isatty()

    def only_reads(self, line: str) -> bool:
        cmd, _, arg = line.lower().partition(" ")
        if cmd in ("/memory", "/mem") and arg.split()[:1] in (["list"], ["status"], ["show"]):
            return True
        return cmd in READ_ONLY and not (READ_ONLY[cmd] and arg.strip())

    async def read_command(self, line: str) -> None:
        from chatclient.ui.panel import ChatLog

        real, page = sys.stdout, ChatLog()
        real.write(f"{ansi(self.theme.dim)}…{RESET}")  # it can take a while (/models)
        real.flush()
        sys.stdout = page  # type: ignore[assignment]
        try:
            await self.attempt(self.handle_command(line))
        finally:
            sys.stdout = real
            real.write(f"\r{CLEAR_LINE}")
            real.flush()
        if is_long(page.text, self.console.width):
            await read(page.text, self.t("page_hint"), self.ptk_style())
        else:
            real.write(page.text)
            real.flush()

    async def attempt(self, job: Awaitable[None]) -> None:
        """Run it; what goes wrong is told, not raised."""
        try:
            await job
        except ChatError as e:
            self.warn(str(e))
        except ProviderError as e:
            self.error(str(e))
        except ValueError as e:
            self.warn(str(e))

    def _draft_key(self) -> str | None:
        return f"draft:{self.chat.session.id}" if self.chat.session else None

    def save_draft(self, text: str) -> None:
        if key := self._draft_key():
            self.chat.store.kv_set(key, text)

    def load_draft(self) -> str:
        key = self._draft_key()
        return (self.chat.store.kv_get(key) or "") if key else ""

    def print_session_header(self) -> None:
        if self.at_home:
            return
        s = self.chat.require_session()
        count = len(self.chat.history())
        fresh = False  # the chat area starts over: the history below is its top
        if self.panel is not None and self.panel.shown_session != s.id:
            self.reset_chat_area()
            fresh = True
        with self.story():
            self.info(
                self.t("session_opened", id=s.id, title=s.title or self.t("untitled"), count=count)
            )
            if count:
                self.show_history(6, top=fresh)

    def redraw_chat(self, skip: int = 0) -> None:
        """Panel layout: the chat area as the chat is now, without its last ``skip``
        messages. (In one column, what was printed stays.)"""
        if self.panel is None:
            return
        self.reset_chat_area()
        msgs = self.chat.history()
        msgs = msgs[: len(msgs) - skip]
        self.panel.hidden_before = max(0, len(msgs) - 6)
        with self.story():
            self.write_messages(msgs[-6:])

    def reset_chat_area(self) -> None:
        """Another conversation: the panel's chat area starts empty, nothing above it."""
        if self.panel is not None:
            self.panel.log.clear()
            self.panel.hidden_before = 0
            self.panel.shown_session = self.chat.require_session().id

    # ── free-model fallback ─────────────────────────────────────────────────

    MAX_FALLBACKS = 3

    async def rewrite(self, model: str | None = None) -> None:
        """A new version of the last reply, in its place."""
        versions = len(self.chat.alternatives()[0])
        mark = f"‹ {versions + 1}/{versions + 1} ›" if versions else ""
        self.redraw_chat(skip=1 if versions else 0)
        self.last_result = None
        try:
            await self.reply(lambda r: self.chat.regenerate(r, model=model), mark)
        finally:
            if self.last_result is None or self.last_result.message is None:
                self.redraw_chat()  # nothing new: the old version is still the reply

    async def reply(
        self, start: Callable[[TurnResult], AsyncIterator[StreamEvent]], mark: str = ""
    ) -> None:
        """Stream a reply; if a free model is busy, retry on another working free model."""
        tried: set[str] = set()
        while True:
            try:
                await self.stream_reply(start, mark)
                result = self.last_result
                if result is not None and result.text and not result.cancelled:
                    self.after_reply_picture()  # auto mode: a picture if it's a moment
                return
            except ProviderError as e:
                ref = self.chat.model_ref()
                if (
                    ref is None
                    or not self.can_fallback(e, ref.model)
                    or len(tried) >= self.MAX_FALLBACKS
                ):
                    if ref is not None and not tried and self.free_model_is_busy(e, ref.model):
                        self.info(self.t("free_busy_hint"))  # switching is the user's choice
                    raise
                self.error(str(e).split("\n")[0])
                tried.add(ref.model)
                drop_working(self.chat.store, ref.provider, ref.model)
                nxt = await self.next_free_model(ref.provider, tried)
                if nxt is None:
                    raise ChatError(self.t("free_none")) from e
                self.chat.set_model(f"{ref.provider}:{nxt}")
                self.warn(self.t("free_switch", old=ref.model, new=nxt))
                start = self.chat.regenerate  # the user message is already saved

    def free_model_is_busy(self, e: ProviderError, model: str) -> bool:
        if not is_free_model(model):
            return False
        if self.last_result is not None and self.last_result.text:
            return False  # part of a reply was already shown
        return e.retryable or e.status in (402, 404)

    def can_fallback(self, e: ProviderError, model: str) -> bool:
        """Only with [models] free_fallback = true: another model mid-chat changes the
        character's voice, so by default that is the user's choice (/free, /model)."""
        return self.chat.config.models.free_fallback and self.free_model_is_busy(e, model)

    async def next_free_model(self, provider_name: str, exclude: set[str]) -> str | None:
        cached = [m for m in load_working(self.chat.store, provider_name) if m not in exclude]
        if cached:
            return cached[0]
        self.info(self.t("free_probing"))
        provider = self.chat.registry.get(provider_name)
        candidates = [m for m in await free_candidates(provider) if m not in exclude]
        results = await find_working(provider, candidates, want=2, max_probes=6)
        working = save_working(self.chat.store, provider_name, results)
        return working[0] if working else None

    async def free_command(self, arg: str) -> None:
        name = find_openrouter(self.chat.registry)
        if name is None:
            raise ChatError(self.t("free_no_openrouter"))
        if not self.chat.registry.get(name).api_key:
            raise ChatError(self.t("key_missing", name=name))
        if arg == "list":
            cached = load_working(self.chat.store, name)
            if not cached:
                self.info(self.t("free_none_cached"))
            for m in cached:
                self.console.print(f"  {name}:{m}", markup=False)
            return
        max_probes = 8
        if arg == "all":
            max_probes = 1000
        elif arg.isdigit():
            max_probes = max(1, int(arg))
        provider = self.chat.registry.get(name)
        candidates = await free_candidates(provider)
        if not candidates:
            raise ChatError(self.t("free_none"))
        n = min(max_probes, len(candidates))
        self.info(self.t("free_testing", n=n, total=len(candidates)))

        def show(r: ProbeResult) -> None:
            if r.ok:
                line = f"  ✓ {r.model}  {r.latency:.1f}s"
                self.console.print(line, style=self.style("user"), markup=False)
            else:
                self.info(f"  ✗ {r.model}  {r.error}")

        want = n if arg == "all" or arg.isdigit() else 3
        results = await find_working(provider, candidates, want=want, max_probes=n, on_result=show)
        working = save_working(self.chat.store, name, results)
        if not working:
            raise ChatError(self.t("free_none"))
        self.chat.set_model(f"{name}:{working[0]}")
        self.known_models = sorted(set(self.known_models) | {f"{name}:{m}" for m in working})
        self.info(self.t("free_selected", model=f"{name}:{working[0]}", n=len(working)))

    # ── streaming ───────────────────────────────────────────────────────────

    async def stream_reply(
        self, start: Callable[[TurnResult], AsyncIterator[StreamEvent]], mark: str = ""
    ) -> None:
        # The reply gets this computer to itself: background memory work pauses (and an
        # interrupted job goes back to the queue).
        self.streaming = True
        self.interrupt_memory_job()
        try:
            with self.story():
                await self._stream_reply(start, mark)
        finally:
            self.streaming = False

    async def _stream_reply(
        self, start: Callable[[TurnResult], AsyncIterator[StreamEvent]], mark: str
    ) -> None:
        if self.chat.require_session().model is None:
            raise ChatError(self.t("no_model"))
        result = TurnResult()
        self.last_result = result
        label = self.assistant_label(self.chat.require_session().model)
        th = self.theme
        out = sys.stdout
        dim = ansi(th.dim)
        color = ansi(self.assistant_color())
        out.write(f"\n{BOLD}{color}{label}{RESET}{self.marked(mark)}\n")
        typing = self.t("typing", name=label)
        out.write(f"{INDENT}{dim}{typing}{RESET}")
        out.flush()
        writer = self.writer(out)
        placeholder = True
        animate = self.ui.typing_indicator and out.isatty()

        async def tick() -> None:
            # "⠹ <name> is typing… 2.4s" until the first words arrive
            frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
            i = 0
            while True:
                await asyncio.sleep(0.1)
                i += 1
                elapsed = time.perf_counter() - result.started
                out.write(
                    f"\r{CLEAR_LINE}{INDENT}{dim}{frames[i % len(frames)]} {typing} {elapsed:.1f}s{RESET}"
                )
                out.flush()

        ticker = asyncio.ensure_future(tick()) if animate else None

        def clear_placeholder() -> None:
            nonlocal placeholder
            if not placeholder:
                return
            placeholder = False
            if ticker is not None:
                ticker.cancel()
            out.write(f"\r{CLEAR_LINE}{INDENT}{writer.base}")
            writer.start_at(len(INDENT))

        async def consume() -> None:
            async for ev in start(result):
                if ev.text:
                    clear_placeholder()
                    writer.write(ev.text)

        task = asyncio.ensure_future(consume())
        self.stream_task = task  # the panel's Ctrl+C stops it (no SIGINT in raw mode)
        loop = asyncio.get_running_loop()

        def on_sigint(signum: int, frame: object) -> None:
            loop.call_soon_threadsafe(task.cancel)

        previous = signal.getsignal(signal.SIGINT)
        try:
            signal.signal(signal.SIGINT, on_sigint)
        except ValueError:  # not in main thread
            previous = None
        try:
            await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise  # we are being shut down, not a user stop
        except BaseException:
            had_text = not placeholder
            clear_placeholder()
            writer.finish()
            out.write("\n" if had_text else f"\r{CLEAR_LINE}")
            out.flush()
            raise
        finally:
            if ticker is not None:
                ticker.cancel()
            if previous is not None:
                signal.signal(signal.SIGINT, previous)

        clear_placeholder()
        writer.finish()
        out.write("\n")
        warn = ansi(th.warn)
        if result.cancelled:
            out.write(f"{INDENT}{warn}{self.t('cancelled')}{RESET}\n")
        elif result.refused:
            out.write(f"{INDENT}{warn}{self.t('refusal')}{RESET}\n")
        elif result.finish_reason in ("length", "max_tokens"):
            out.write(f"{INDENT}{warn}{self.t('truncated_len')}{RESET}\n")
        engine = self.chat.memory
        if engine is not None and engine.struggling and not self.memory_warned:
            self.memory_warned = True  # once per run: a hint, not nagging
            hint = self.t("memory_struggling", error=engine.last_failure)
            out.write(f"{INDENT}{warn}{hint}{RESET}\n")
        out.write("\n")
        out.flush()

    def stats_line(self, r: TurnResult) -> str:
        """Speed and size of a reply (/prompt shows it)."""
        parts = []
        out_tokens = r.usage.completion_tokens if r.usage else None
        gen_time = r.elapsed - (r.time_to_first_token or 0)
        if out_tokens:
            parts.append(f"{out_tokens} tok")
            if gen_time > 0.05:
                parts.append(f"{out_tokens / gen_time:.1f} tok/s")
        if r.usage and r.usage.prompt_tokens:
            parts.append(f"ctx {r.usage.prompt_tokens}")
        if r.time_to_first_token is not None:
            parts.append(f"ttft {r.time_to_first_token:.2f}s")
        if r.usage and r.usage.load_seconds and r.usage.load_seconds >= 0.5:
            parts.append(self.t("model_load", s=f"{r.usage.load_seconds:.1f}"))
        parts.append(f"{r.elapsed:.1f}s")
        if r.model and r.model != self.chat.require_session().model:
            parts.append(r.model)  # a one-off /regen <model>
        if r.recalled:
            parts.append(self.t("recalled_n", n=r.recalled))
        if r.context and r.context.dropped:
            parts.append(self.t("dropped_context", n=r.context.dropped))
        return " · ".join(parts)

    # ── commands ────────────────────────────────────────────────────────────

    async def handle_command(self, line: str) -> None:
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()
        cmd = cmd.lower()
        match cmd:
            case "/help" | "/?":
                self.console.print(help_text(self.t, arg), markup=False)
            case "/quit" | "/exit" | "/q":
                self.running = False
            case "/clear" | "/cls":
                if self.panel is not None:
                    self.panel.log.clear()
                    self.panel.hidden_before = 0  # nothing above a cleared screen
                else:
                    self.console.clear()
            case "/home":
                if not self.panel_possible():
                    raise ChatError(self.t("home_impossible"))
                self.home = self.layout_changed = True  # the main loop goes there
            case "/layout":
                self.layout_command(arg)
            case "/new":
                await self.new_command(arg)
            case "/chats" | "/sessions" | "/switch":  # the last two: names of before
                await self.chats_command(arg)
            case "/next" | "/prev":
                await self.switch_alternative(1 if cmd == "/next" else -1)
            case "/rename":
                if not arg:
                    raise ChatError("/rename <title>")
                self.chat.store.update_session(self.chat.require_session().id, title=arg)
                self.chat.refresh()
                self.info(self.t("renamed", title=arg))
            case "/delete":
                await self.delete_session(arg)
            case "/history":
                n = int(arg) if arg.isdigit() else 20
                self.show_history(n)
            case "/model":
                spec = await self.pick_model(
                    self.t("pick_model"), arg, self.chat.require_session().model
                )
                if spec is None:
                    return
                ref = self.chat.set_model(spec)
                self.info(self.t("model_set", model=str(ref)))
            case "/models":
                await self.show_models(arg or None)
            case "/providers":
                self.show_providers()
            case "/system":
                self.system_command(arg)
            case "/set":
                self.set_command(arg)
            case "/regen" | "/retry":
                await self.rewrite(arg or None)
            case "/edit":
                await self.edit_command(arg)
            case "/continue" | "/cont":
                await self.reply(self.chat.continue_reply)
            case "/ooc":
                await self.ooc_command(arg)
            case "/note":
                self.note_command(arg)
            case "/copy":
                self.copy_command(arg)
            case "/export":
                self.export_command(arg)
            case "/setup":
                await self.setup_wizard()
            case "/private":
                self.private_command(arg)
            case "/content":
                self.content_command(arg)
            case "/utility":
                self.utility_command(arg)
            case "/pic" | "/picture":
                await self.pic_command(arg)
            case "/memory" | "/mem":
                await self.memory_command(arg)
            case "/recall":
                await self.recall_command(arg)
            case "/summary":
                self.summary_command()
            case "/prompt":
                self.prompt_command()
            case "/free":
                await self.free_command(arg)
            case "/char" | "/character":
                await self.char_command(arg)
            case "/persona":
                await self.persona_command(arg)
            case "/theme":
                self.theme_command(arg)
            case "/key" | "/keys":
                await self.key_command(arg)
            case "/undo":
                n = self.chat.undo()
                self.redraw_chat()
                self.info(self.t("undone", n=n))
            case "/search":
                self.search(arg)
            case "/import":
                self.import_command(arg)
            case "/open":
                self.open_command(arg)
            case "/config":
                root = self.paths.data_dir
                self.info(f"config:     {self.paths.config_file}")
                self.info(f"characters: {root / 'characters'}")
                self.info(f"personas:   {root / 'personas'}")
                self.info(f"plain chats: {root / 'plain-chats'}")
                self.info(f"index:      {self.paths.db_file}")
                self.info(f"logs:       {self.paths.log_file}")
            case _:
                self.warn(self.t("unknown_command", cmd=cmd))

    # ── pickers & alternatives ──────────────────────────────────────────────

    async def load_models(self) -> None:
        """Ask every provider for its models, once (again after a failure or a new key)."""
        if self.models_loaded:
            return
        self.info(self.t("listing_models"))
        reg = self.chat.registry
        self.models_loaded = True
        found: set[str] = set()
        for name, models in (await reg.list_models()).items():
            if isinstance(models, list):
                found |= {f"{name}:{m}" for m in models}
            elif reg.needs_key(name) and reg.keys.get(name, reg.configs[name]):
                self.warn(str(models))  # it has a key, so its models are missed
                self.models_loaded = False
        self.known_models = sorted(found)

    async def pick_model(
        self, title: str, typed: str = "", current: str | None = None, off: str = ""
    ) -> str | None:
        """A "provider:model" as typed, or chosen from the list; part of a name narrows the
        list. ``off``: the label of an extra first choice, returned as "off"."""
        provider, _, model = typed.partition(":")
        if model and provider in self.chat.registry.configs:
            return typed  # also works for a model its provider doesn't list
        await self.load_models()
        if not self.known_models:
            raise ChatError(self.t("no_models_found"))
        if typed:
            same = [m for m in self.known_models if m.partition(":")[2] == typed]
            if len(same) == 1:
                return same[0]
        items = [PickItem(m, m) for m in self.known_models]
        if typed and not matching(items, typed):
            self.warn(self.t("no_model_matches", text=typed))
            typed = ""
        if off:
            items.insert(0, PickItem("off", off))
        return await self.pick(title, items, current, typed)

    async def chats_command(self, arg: str) -> None:
        """/chats [name|number]: go on with a chat where it stopped."""
        if arg.lstrip("#").isdigit():
            sid = int(arg.lstrip("#"))
        else:
            items = self.chat_items()
            hits = matching(items, arg)
            if not hits:
                self.warn(self.t("no_chat_matches", text=arg))
                arg = ""
            if arg and len(hits) == 1:
                sid = hits[0].value
            else:
                current = self.chat.require_session().id
                sid = await self.pick(self.t("pick_chat"), items, current, arg)
                if sid is None:
                    return
        self.chat.open_session(sid)
        self.print_session_header()

    def chat_items(self, empty: bool = True, character: int | None = None) -> list[PickItem]:
        """Every chat, the latest first; the character is named when the title doesn't.
        ``empty``: also those nothing was said in; ``character``: only those with it."""
        names = {c.id: c.name for c in self.chat.store.list_characters("ai")}
        items = []
        for it in self.chat.store.list_sessions(limit=1000):
            s = it.session
            if not empty and not it.message_count:
                continue
            if character is not None and s.character_id != character:
                continue
            title = s.title or self.t("untitled")
            name = names.get(s.character_id, "")
            parts = [
                name if name not in title else "",
                s.model or "—",
                f"{it.message_count} message{'s' if it.message_count != 1 else ''}",
                s.updated_at[:10],
            ]
            items.append(PickItem(s.id, f"#{s.id} {title}", " · ".join(p for p in parts if p)))
        return items

    async def switch_alternative(self, step: int) -> None:
        msg = self.chat.switch_alternative(step)
        if msg is None:  # past the newest version: write a new one
            await self.rewrite()
            return
        if self.panel is not None:
            self.redraw_chat()
        else:
            sys.stdout.write("\n")
            self.write_messages([msg])
        self.info(self.t("alt_hint"))

    def theme_command(self, arg: str) -> None:
        name = arg.strip().lower()
        if not name:
            current = self.theme.name
            for key, th in PRESETS.items():
                marker = "▸" if key == current else " "
                self.console.print(f" {marker} {key:<8} ", end="", markup=False)
                samples = (
                    (th.accent, f"{self.t('theme_sample_name')} "),
                    (th.text, f"{self.t('theme_sample_text')} "),
                    (th.action, f"{self.t('theme_sample_action')} "),
                    (th.speech, f"{self.t('theme_sample_speech')} "),
                    (th.user, self.t("you")),
                )
                for color, sample in samples:
                    italic = "italic" if color == th.action else ""
                    self.console.print(
                        sample, style=rich_style(color, italic), end="", markup=False
                    )
                self.console.print()
            self.info(self.t("theme_hint"))
            return
        if name == "reset":
            self.chat.store.kv_set(THEME_KEY, "")
        elif name in PRESETS:
            self.chat.store.kv_set(THEME_KEY, name)
        else:
            raise ChatError(self.t("theme_unknown", name=name, names=", ".join(PRESETS)))
        self.apply_theme()
        self.info(self.t("theme_set", name=self.theme.name))

    async def delete_session(self, arg: str) -> None:
        if arg.lower() in ("all", "chats"):
            await self.delete_all(arg.lower())
            return
        if not arg.lstrip("#").isdigit():
            raise ChatError(self.t("delete_usage"))
        sid = int(arg.lstrip("#"))
        target = self.chat.store.get_session(sid)
        if target is None:
            raise ChatError(f"session {sid} not found")
        question = self.t("confirm_delete", id=sid, title=target.title or self.t("untitled"))
        if self.panel is not None:
            answer = await self.panel.ask(question)
        else:
            confirm: PromptSession[str] = PromptSession()
            answer = await confirm.prompt_async(question)
        if answer.strip().lower() not in ("y", "yes", "e", "evet"):
            self.info(self.t("aborted"))
            return
        was_current = self.chat.require_session().id == sid
        self.chat.delete_session(sid)
        if was_current:
            self.chat.resume_or_create()
            self.print_session_header()  # (the panel starts its chat area over here)
        self.info(self.t("deleted", id=sid))

    def show_history(self, n: int, top: bool = False) -> None:
        """top: the chat area was just emptied, so the rest is above (panel: scroll up).
        Not for /history, which only repeats what is shown."""
        msgs = self.chat.history(limit=n)
        if msgs:
            sys.stdout.write("\n")
        if self.panel is not None and top:
            self.panel.hidden_before = max(0, len(self.chat.history()) - len(msgs))
        self.write_messages(msgs)

    def write_messages(self, msgs: list[Any]) -> None:
        you = self.user_label()
        pictures = self.history_pictures(msgs)
        s = self.chat.require_session()
        for m in msgs:
            if m.role == "user":
                self.write_message(you, self.theme.user, m.content)
            else:
                mark = ""
                if m.id == s.head_message_id:
                    sibs, index = self.chat.alternatives()
                    mark = f"‹ {index + 1}/{len(sibs)} ›" if len(sibs) > 1 else ""
                label, color = self.assistant_label(m.model), self.assistant_color()
                self.write_message(label, color, m.content, mark)
                if m.id in pictures:  # the picture drawn for this reply, where it belongs
                    self.draw_now(pictures[m.id])

    async def show_models(self, provider: str | None) -> None:
        names = [provider] if provider else None
        if provider:
            self.chat.registry.get(provider)  # validate
        self.info(self.t("listing_models"))
        results = await self.chat.registry.list_models(names)
        found: list[str] = []
        for name, models in results.items():
            if isinstance(models, ProviderError):
                if provider:  # only show errors when asked about a specific provider
                    self.error(str(models))
                else:
                    self.info(f"  {name}: {models}")
                continue
            self.heading(name)
            for m in models:
                ref = f"{name}:{m}"
                found.append(ref)
                self.console.print(f"  {ref}", markup=False)
        self.known_models = sorted(set(self.known_models) | set(found))

    def show_providers(self) -> None:
        table = Table(box=None, header_style=self.style("accent", "bold"), pad_edge=False)
        for col in ("name", "type", "endpoint", "key"):
            table.add_column(col)
        for name in self.chat.registry.names():
            pc = self.chat.registry.configs[name]
            try:
                p = self.chat.registry.get(name)
                endpoint = p.describe()
                has_key = "✓" if p.api_key else ("—" if pc.type in ("ollama", "echo") else "✗")
            except ProviderError as e:
                endpoint, has_key = str(e), "?"
            table.add_row(name, pc.type, endpoint, has_key)
        self.console.print(table)

    def system_command(self, arg: str) -> None:
        if not arg:
            prompt = self.chat.effective_system_prompt()
            custom = self.chat.require_session().system_prompt is not None
            self.info("(custom)" if custom else "(default)")
            self.console.print(prompt, markup=False)
        elif arg.lower() == "reset":
            self.chat.set_system_prompt(None)
            self.info(self.t("system_reset"))
        else:
            self.chat.set_system_prompt(arg)
            self.info(self.t("system_set"))

    def set_command(self, arg: str) -> None:
        if not arg:
            params = self.chat.gen_params()
            overrides = self.chat.require_session().params
            for name in PARAM_TYPES:
                if name == "context_tokens":
                    ref = self.chat.model_ref()
                    value: Any = self.chat.context_budget(ref, params) if ref else None
                else:
                    value = getattr(params, name)
                mark = "*" if name in overrides else " "
                shown = "default" if value is None else value
                self.console.print(f" {mark} {name:<20} {shown}", markup=False)
            self.info("  (* = set for this session)")
            return
        try:
            parts = shlex.split(arg)
        except ValueError:
            parts = arg.split()
        if len(parts) < 2:
            raise ChatError("/set <name> <value|reset>")
        name, raw = parts[0], " ".join(parts[1:])
        value = self.chat.set_param(name, raw)
        if value is None:
            self.info(self.t("param_reset", name=name))
        else:
            self.info(self.t("param_set", name=name, value=value))

    def search(self, arg: str) -> None:
        all_sessions = False
        if arg.startswith("--all"):
            all_sessions, arg = True, arg[5:].strip()
        if len(arg.strip()) < 3:
            self.warn(self.t("search_short"))
            return
        sid = None if all_sessions else self.chat.require_session().id
        hits = self.chat.store.search(arg, session_id=sid)
        if not hits:
            self.info(self.t("no_results"))
            return
        for h in hits:
            when = h.message.created_at[:16].replace("T", " ")
            where = f"#{h.message.session_id} " if all_sessions else ""
            who = self.t("you") if h.message.role == "user" else "AI"
            self.console.print(
                f"{where}{when} {who}: ", style=self.style("dim"), end="", markup=False
            )
            self.console.print(h.snippet, markup=False)


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


async def run_repl(
    chat: ChatService,
    t: Translator,
    paths: AppPaths,
    notes: list[str],
    home: bool = False,
) -> None:
    repl = Repl(chat, t, paths, home)
    with contextlib.suppress(asyncio.CancelledError):
        await repl.run(notes)
    sys.stdout.write(f"{ansi(repl.theme.dim)}bye{RESET}\n")
