"""Long command output (/prompt, /help, /models…) is read on a page of its own, and Esc goes
back to the chat as it was. The panel layout shows the page in its chat area; in one column
it is a screen of its own (``read``), like a pager."""

from __future__ import annotations

import re
from typing import Any

from prompt_toolkit.application import Application
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples, to_formatted_text
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import FormattedTextControl, HSplit, Layout, Window
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from prompt_toolkit.styles import BaseStyle
from prompt_toolkit.utils import get_cwidth

SHORT_ROWS = 3  # up to this many rows is a short message, more is a page
WHEEL_ROWS = 3
_ESCAPES = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def plain(text: str) -> str:
    return _ESCAPES.sub("", text)


def rows_of(line: str, width: int) -> int:
    """Screen rows a line takes once it is wrapped."""
    return max(1, -(-get_cwidth(plain(line)) // max(1, width)))


def is_long(text: str, width: int) -> bool:
    lines = text.strip("\n").split("\n")
    return len(lines) > SHORT_ROWS or sum(rows_of(x, width) for x in lines) > SHORT_ROWS


class Page:
    """Text with a first visible line."""

    def __init__(self, text: str):
        self.lines = text.strip("\n").split("\n")
        self.top = 0

    def last_top(self, width: int, height: int) -> int:
        """The first line of the last screenful."""
        used = 0
        for i in range(len(self.lines) - 1, -1, -1):
            used += rows_of(self.lines[i], width)
            if used > height:
                return min(i + 1, len(self.lines) - 1)
        return 0

    def move(self, lines: int, width: int, height: int) -> None:
        self.top = max(0, min(self.top + lines, self.last_top(width, height)))

    def visible(self, height: int) -> StyleAndTextTuples:
        return to_formatted_text(ANSI("\n".join(self.lines[self.top : self.top + height])))


class _PageText(FormattedTextControl):
    def __init__(self, text: Any, move: Any):
        super().__init__(text)
        self.move = move

    def mouse_handler(self, mouse_event: MouseEvent) -> Any:
        if mouse_event.event_type == MouseEventType.SCROLL_UP:
            self.move(-WHEEL_ROWS)
        elif mouse_event.event_type == MouseEventType.SCROLL_DOWN:
            self.move(WHEEL_ROWS)
        else:
            return NotImplemented
        return None


async def read(text: str, hint: str, style: BaseStyle) -> None:
    """Show the text full screen until Esc; the terminal then looks as it did before."""
    page = Page(text)

    def size() -> tuple[int, int]:
        s = app.output.get_size()
        return s.columns, max(1, s.rows - 1)

    def move(lines: int) -> None:
        page.move(lines, *size())
        app.invalidate()

    kb = KeyBindings()
    for keys, step in (
        (("up", "k"), lambda: -1),
        (("down", "j"), lambda: 1),
        (("pageup",), lambda: -size()[1]),
        (("pagedown", "space"), lambda: size()[1]),
        (("home",), lambda: -len(page.lines)),
        (("end",), lambda: len(page.lines)),
    ):
        for key in keys:
            kb.add(key)(lambda event, step=step: move(step()))
    for key in ("escape", "q", "enter", "c-c", "c-d"):
        kb.add(key, eager=True)(lambda event: event.app.exit())

    body = Window(_PageText(lambda: page.visible(size()[1]), move), wrap_lines=True)
    bar = Window(FormattedTextControl(lambda: f" {hint}"), height=1, style="class:bottom-toolbar")
    app: Application[None] = Application(
        layout=Layout(HSplit([body, bar])),
        key_bindings=kb,
        style=style,
        full_screen=True,
        mouse_support=True,
    )
    await app.run_async()
