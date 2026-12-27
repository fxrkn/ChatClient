"""The home screen: a big greeting with a short menu under it, and nothing else.

It fills the terminal by itself, before a chat layout opens. The latest chat is already
open underneath, so every command always has a chat to work with; the menu only decides
which one the layout then shows. A command typed here runs on a clean screen and comes back;
only those in ``HOME_DOCS`` can be, since the chat underneath isn't seen. To add a menu entry, add it in ``Home.menu`` and, if it
leads to a list, that list in ``Home.page``.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from prompt_toolkit.application import Application
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import HSplit, Layout, VerticalAlign, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension

from chatclient import greetings, selfupdate
from chatclient.i18n import COMMAND_DOCS, HOME_DOCS, CommandDoc
from chatclient.ui.bigtext import big_text
from chatclient.ui.picker import Picker, PickItem

if TYPE_CHECKING:
    from chatclient.ui.repl import Repl

log = logging.getLogger(__name__)

GREETING_KEY = "last_greeting"
TITLE_CHARS = 32  # of the latest chat, next to Continue
COMMAND_WIDTH = 76  # of the command line and its list
COMMAND_ROWS = 8


@dataclass(frozen=True)
class Go:
    """What an entry does: "page" shows another list here; the others leave the screen:
    "chat" (open it), "start" (a new chat with a character, None: without), "create",
    "run" (a command) or "quit". "command": the command line, here."""

    kind: str
    to: Any = None


class Page:
    def __init__(self, title: str, items: list[PickItem]):
        self.title = title  # "" for the menu itself
        self.list = Picker(title, items)
        self.typed = ""  # in the menu: the beginning of a name


def runnable(line: str) -> CommandDoc | None:
    """The home command this line is, with all it needs."""
    words = line.split()
    for doc in sorted(HOME_DOCS, key=lambda d: -len(d.command)):
        name = doc.command.split()
        if [w.lower() for w in words[: len(name)]] == name:
            enough = len(words) > len(name) or not doc.args.startswith("<")
            return doc if enough else None
    return None


class CommandPage(Page):
    """A command line; under it the commands that fit what is typed."""

    def __init__(self) -> None:
        super().__init__("", [])
        self.set("/")

    def set(self, line: str) -> None:
        self.line = line
        low = " ".join(line.lower().split())
        docs = [
            d
            for d in HOME_DOCS
            if d.command.startswith(low) or f"{low} ".startswith(f"{d.command} ")
        ]
        width = max(len(d.usage) for d in HOME_DOCS)
        self.list.items = [PickItem(d, f"{d.usage:<{width}}", d.text) for d in docs]
        self.list.index = 0

    def enter(self) -> str | None:
        """The line to run; None: something is still missing, or there is no such command."""
        if self.list.index == 0 and runnable(self.line):
            return self.line.strip()
        self.complete()
        return self.line.strip() if runnable(self.line) else None

    def complete(self) -> None:
        item = self.list.selected()
        if item is not None and not self.line.lower().startswith(f"{item.value.command} "):
            self.set(item.value.command + (" " if item.value.args else ""))


class Home:
    def __init__(self, repl: Repl, greeting: str, command: bool = False):
        self.repl = repl
        self.greeting = greeting
        self.pages = [Page("", self.menu())]
        if command:
            self.pages.append(CommandPage())
        self.app: Application[Go | None] = self._build()

    # ── what can be chosen ──────────────────────────────────────────────────

    def menu(self) -> list[PickItem]:
        t, chats = self.repl.t, self.repl.chat_items(empty=False)
        items = []
        if chats:
            latest = self.repl.chat.require_session().id
            if latest not in {c.value for c in chats}:  # left empty: the one before it
                latest = chats[0].value
            session = self.repl.chat.store.get_session(latest)
            title = (session.title if session else "") or t("untitled")
            if len(title) > TITLE_CHARS:
                title = title[: TITLE_CHARS - 1].rstrip() + "…"
            items.append(PickItem(Go("chat", latest), t("home_continue"), title))
        new = Go("page", "new") if self.repl.char_names() else Go("start")
        items.append(PickItem(new, t("home_new")))
        if chats:
            items.append(PickItem(Go("page", "chats"), t("home_chats")))
        items.append(PickItem(Go("page", "characters"), t("home_characters")))
        items.append(PickItem(Go("command"), t("home_command"), "/"))
        return items

    def page(self, to: str | int) -> Page:
        """A list behind the menu; a number: the chats with that character."""
        repl, t = self.repl, self.repl.t
        chars = repl.chat.store.list_characters("ai")
        if to == "new":
            items = [PickItem(Go("start", c.id), c.name) for c in chars]
            return Page(t("home_new"), [*items, PickItem(Go("start"), t("plain_chat"))])
        if to == "chats":
            return Page(t("home_chats"), self._chats())
        if to == "characters":
            items = [PickItem(Go("page", c.id), c.name) for c in chars]
            return Page(t("home_characters"), [*items, PickItem(Go("create"), t("home_create"))])
        name = next(c.name for c in chars if c.id == to)
        new = PickItem(Go("start", to), t("home_new_chat"))
        return Page(name, [new, *self._chats(character=int(to))])

    def _chats(self, character: int | None = None) -> list[PickItem]:
        items = self.repl.chat_items(empty=False, character=character)
        return [PickItem(Go("chat", i.value), i.label, i.hint) for i in items]

    # ── keys ────────────────────────────────────────────────────────────────

    def choose(self) -> Go | None:
        """Enter: a list opens here, or this is where the user wants to go."""
        page = self.pages[-1]
        if isinstance(page, CommandPage):
            line = page.enter()
            return self.command(line) if line else None
        item = page.list.selected()
        if item is None:
            return None
        if item.value.kind == "page":
            self.pages.append(self.page(item.value.to))
            return None
        if item.value.kind == "command":
            self.pages.append(CommandPage())
            return None
        return item.value

    def command(self, line: str) -> Go | None:
        """What this screen has itself opens here; the rest is run by the caller."""
        doc = runnable(line)
        name = doc.command if doc else ""
        if name == "/quit":
            return Go("quit")
        if name == "/char new":
            return Go("create")
        if name not in ("/new", "/chats", "/char list"):
            return Go("run", line)
        page = self.page({"/new": "new", "/chats": "chats"}.get(name, "characters"))
        wanted = " ".join(line.split()[len(name.split()) :])
        if wanted and name != "/char list":
            page.list.set_filter(f"#{wanted}" if wanted.isdigit() else wanted)
            hits = page.list.visible()
            if len(hits) == 1:
                return hits[0].value
            if not hits:
                page.list.set_filter("")
        self.pages.append(page)
        return None

    def type(self, text: str) -> None:
        """In a list it narrows; in the menu it goes to the entry that starts like that."""
        page = self.pages[-1]
        if isinstance(page, CommandPage):
            page.set(page.line + text)
            return
        if len(self.pages) > 1:
            page.list.type(text)
            return
        if text == "/":
            self.pages.append(CommandPage())
            return
        labels = [i.label.lower() for i in page.list.items]
        for typed in (page.typed + text.lower(), text.lower()):  # else a new word begins
            hit = next((i for i, label in enumerate(labels) if label.startswith(typed)), None)
            if hit is not None:
                page.typed, page.list.index = typed, hit
                return
        page.typed = ""

    def move(self, step: int) -> None:
        self.pages[-1].typed = ""
        self.pages[-1].list.move(step)

    def back(self) -> bool:
        """False: this is the menu, there is nothing to go back to."""
        if len(self.pages) == 1:
            return False
        self.pages.pop()
        return True

    def _keys(self) -> KeyBindings:
        kb = KeyBindings()

        @kb.add("enter")
        def _enter(event: KeyPressEvent) -> None:
            if (go := self.choose()) is not None:
                event.app.exit(result=go)

        @kb.add("up")
        def _up(event: KeyPressEvent) -> None:
            self.move(-1)

        @kb.add("down")
        def _down(event: KeyPressEvent) -> None:
            self.move(1)

        @kb.add("escape", eager=True)
        def _back(event: KeyPressEvent) -> None:
            self.back()

        @kb.add("c-c")
        def _cancel(event: KeyPressEvent) -> None:
            if not self.back():
                event.app.exit(result=None)

        @kb.add("c-d")
        def _quit(event: KeyPressEvent) -> None:
            event.app.exit(result=None)

        @kb.add("backspace")
        def _erase(event: KeyPressEvent) -> None:
            page = self.pages[-1]
            if isinstance(page, CommandPage):
                if len(page.line) > 1:
                    page.set(page.line[:-1])
                else:
                    self.back()
                return
            page.typed = page.typed[:-1]
            if len(self.pages) > 1:
                page.list.backspace()

        @kb.add("tab")
        def _complete(event: KeyPressEvent) -> None:
            page = self.pages[-1]
            if isinstance(page, CommandPage):
                page.complete()

        @kb.add(Keys.BracketedPaste)
        def _paste(event: KeyPressEvent) -> None:  # a file's path, for /import
            page, lines = self.pages[-1], event.data.strip().splitlines()
            if isinstance(page, CommandPage) and lines:
                page.set(lines[0] if lines[0].startswith("/") and page.line == "/"
                         else page.line + lines[0])  # fmt: skip

        @kb.add("<any>")
        def _type(event: KeyPressEvent) -> None:
            if event.data and event.data.isprintable():
                self.type(event.data)

        return kb

    # ── drawing ─────────────────────────────────────────────────────────────

    def _build(self) -> Application[Go | None]:
        content = Window(
            FormattedTextControl(self.render, focusable=True, show_cursor=False),
            height=lambda: Dimension.exact(len(self.lines())),
        )
        return Application(
            layout=Layout(HSplit([content], align=VerticalAlign.CENTER)),
            key_bindings=self._keys(),
            style=self.repl.ptk_style(),
            full_screen=True,
        )

    def lines(self) -> list[StyleAndTextTuples]:
        """The greeting and the list, each centred as one block."""
        size = self.app.output.get_size()
        page = self.pages[-1]
        page.list.max_rows = max(3, min(10, size.rows - 10))
        if isinstance(page, CommandPage):
            page.list.max_rows = min(page.list.max_rows, COMMAND_ROWS)
            rows = self._command_rows(page, size.columns)
        else:
            rows = self._rows(page)
        news = self._news() if len(self.pages) == 1 else []
        art = big_text(self.greeting, size.columns - 4, size.rows - len(rows) - len(news) - 4)
        head: list[StyleAndTextTuples] = [[("class:accent", line)] for line in art]
        below = _centred(news, size.columns)
        return [*_centred(head, size.columns), [], [], *_centred(rows, size.columns), *below]

    def _news(self) -> list[StyleAndTextTuples]:
        version = selfupdate.newer(self.repl.chat.store)
        if not version:
            return []
        return [[], [("class:picker.hint", self.repl.t("home_update", version=version))]]

    def _command_rows(self, page: CommandPage, columns: int) -> list[StyleAndTextTuples]:
        """Always the same size, so nothing moves while typing."""
        t, width = self.repl.t, max(20, min(COMMAND_WIDTH, columns - 4))
        typed = page.line[-(width - 6) :]  # the end of a long path
        out: list[StyleAndTextTuples] = [
            [("class:prompt-arrow", "  › "), ("class:picker.title", typed), ("reverse", " ")],
            [],
        ]
        if page.list.items:
            out += self._list_rows(page)
        else:
            low = page.line.lower().strip()
            known = next(
                (d.command for d in COMMAND_DOCS if d.command.startswith(low.split()[0])), ""
            )
            note = t("home_command_chat", cmd=known) if known else t("home_command_unknown")
            out.append([("class:picker.hint", f"    {note}")])
        out += [[] for _ in range(page.list.max_rows + 3 - len(out))]
        return [_fitted(line, width) for line in out]

    def _rows(self, page: Page) -> list[StyleAndTextTuples]:
        out: list[StyleAndTextTuples] = []
        if page.title:
            typed = f"  {page.list.filter}" if page.list.filter else ""
            out += [[("class:picker.title", f"  {page.title}"), ("class:picker.hint", typed)], []]
        return out + self._list_rows(page)

    def _list_rows(self, page: Page) -> list[StyleAndTextTuples]:
        out: list[StyleAndTextTuples] = []
        line: StyleAndTextTuples = []
        for style, text, *_ in page.list.rows():
            if text == "\n":
                out.append(line)
                line = []
            else:
                line.append((style, text.rstrip("\n")))
                if text.endswith("\n"):
                    out.append(line)
                    line = []
        return out

    def render(self) -> StyleAndTextTuples:
        out: StyleAndTextTuples = []
        for i, line in enumerate(self.lines()):
            out += ([("", "\n")] if i else []) + line
        return out


def _centred(lines: list[StyleAndTextTuples], columns: int) -> list[StyleAndTextTuples]:
    width = max((sum(len(f[1]) for f in line) for line in lines), default=0)
    pad = " " * max(0, (columns - width) // 2)
    return [[("", pad), *line] for line in lines]


def _fitted(line: StyleAndTextTuples, width: int) -> StyleAndTextTuples:
    """Exactly this wide: cut off with an ellipsis, or filled up."""
    out: StyleAndTextTuples = []
    left = width
    for style, text, *_ in line:
        if len(text) > left:
            out.append((style, text[: left - 1] + "…" if left else ""))
            left = 0
            break
        out.append((style, text))
        left -= len(text)
    return [*out, ("", " " * left)]


class HomeScreen:
    """Mixin for :class:`Repl`."""

    async def home_screen(self: Repl) -> None:
        """Returns with the chosen chat open, for the layout to show, or with ``running``
        off: the user left."""
        store = self.chat.store
        greeting = greetings.choose(store.kv_get(GREETING_KEY))
        store.kv_set(GREETING_KEY, greeting)
        command = False  # start in the command line
        news = asyncio.ensure_future(selfupdate.look(store))
        while True:
            app = Home(self, greeting, command).app
            news.add_done_callback(lambda _, app=app: app.invalidate())
            go = await app.run_async()
            command = False
            if go is None or go.kind == "quit":
                self.running = False
                return
            if go.kind == "chat":
                self.chat.open_session(go.to)
                return
            before = self.chat.require_session()
            if go.kind == "run":
                await self.run_from_home(go.to)
                if not self.running:
                    return
                made = self.chat.require_session()
                if go.to.lower().startswith("/setup") and made.id != before.id:
                    return  # with a new character: to its chat
                again = [PickItem(False, self.t("home_back")),
                         PickItem(True, self.t("home_command"))]  # fmt: skip
                command = bool(await self.pick("", again))
                continue
            if go.kind == "start":
                unused = not before.character_id and not self.chat.history()
                if go.to is not None or not unused:  # an empty plain chat is a new one
                    self.chat.new_session(character_id=go.to)
                return
            await self.create_char()
            if self.chat.require_session().id != before.id:
                return

    async def run_from_home(self: Repl, line: str) -> None:
        """A command with a screen of its own; the chat underneath isn't shown, and what
        was being written there stays."""
        if self.ui.clear_on_start:
            self.console.clear()
        self.info(f"› {line}")
        self.at_home = True
        try:
            await self.attempt(self.handle_command(line))
        except (KeyboardInterrupt, EOFError):
            self.info(self.t("aborted"))
        finally:
            self.at_home = False
