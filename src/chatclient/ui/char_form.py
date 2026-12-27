"""The screen a new character is made on: every question is a tab, in one row at the top.

Answers stay where they were typed, so any question can be opened again and changed until
the last tab, which shows them all and saves. ←/→ go from question to question; once an
answer is being typed they move in the text, and leave the question at its ends. To add a
question, add it to ``QUESTIONS`` and use its answer in ``CharacterForm.answers``.
"""

from __future__ import annotations

import asyncio
import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from prompt_toolkit.application import Application, in_terminal
from prompt_toolkit.application.current import set_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import (
    BufferControl,
    ConditionalContainer,
    FormattedTextControl,
    HSplit,
    Layout,
    VSplit,
    Window,
)
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.processors import BeforeInput

from chatclient.char_builder import (
    WizardAnswers,
    age_ok,
    build_card,
    generate_field,
    options,
)
from chatclient.characters import Card
from chatclient.providers.base import ProviderError
from chatclient.providers.registry import parse_model_ref

if TYPE_CHECKING:
    from chatclient.ui.repl import Repl

WIDTH = 80
LABEL_WIDTH = 10  # of the answers on the last tab


@dataclass(frozen=True)
class Question:
    key: str  # its texts are form_<key> (the tab), form_<key>_q and form_<key>_hint
    choices: str = ""  # a list from char_builder.OPTIONS; "": a text
    own_words: bool = False  # the list ends with a line to type on
    long: bool = False  # Alt+Enter starts a new line


QUESTIONS = (
    Question("name"),
    Question("content", choices="content"),
    Question("age"),
    Question("gender", choices="gender", own_words=True),
    Question("who", long=True),
    Question("story", long=True),
    Question("opening", long=True),
)
SAVE = len(QUESTIONS)  # the last tab
ACTIONS = ("start", "save")  # what Enter does there


class CharacterForm:
    def __init__(self, repl: Repl):
        self.repl = repl
        self.at = 0
        self.seen = {0}
        self.text = {q.key: Buffer(multiline=True) for q in QUESTIONS}
        self.choice: dict[str, int | None] = {"content": 0, "gender": None}
        self.action = 0
        self.editing = False  # the answer is being changed: ←/→ move in the text
        self.notice = ""
        self.leaving = False  # Esc was pressed once
        self.writing: asyncio.Future[None] | None = None  # the AI's opening line
        for buffer in self.text.values():
            buffer.on_text_changed += self._typed
        self.app: Application[str | None] = self._build()

    # ── answers ─────────────────────────────────────────────────────────────

    @property
    def question(self) -> Question | None:
        return QUESTIONS[self.at] if self.at < SAVE else None

    def said(self, key: str) -> str:
        return self.text[key].text.strip()

    def rows(self, q: Question) -> list[str]:
        """The lines of a list to choose from."""
        own = [self.repl.t("form_own_words")] if q.own_words else []
        return [o.label for o in options(q.choices)] + own

    def on_own_words(self) -> bool:
        q = self.question
        return bool(q and q.own_words and self.choice[q.key] == len(options(q.choices)))

    def typing(self) -> bool:
        q = self.question
        return q is not None and (not q.choices or self.on_own_words())

    def shown(self, q: Question) -> str:
        """The answer in one line; "" when there is none."""
        if q.choices:
            i, opts = self.choice[q.key], options(q.choices)
            if i is None:
                return ""
            if i < len(opts):
                return opts[i].label
        return " ".join(self.said(q.key).split())

    def problem(self, q: Question) -> str:
        """Why the character can't be saved with this answer."""
        if q.key == "name" and not self.said("name"):
            return self.repl.t("form_name_needed")
        if q.key == "age" and not age_ok(self.said("age"), self.answers().content):
            return self.repl.t("age_adult_needed")
        return ""

    def answers(self) -> WizardAnswers:
        def chosen(key: str) -> str:
            i, opts = self.choice[key], options(key)
            if i is None:
                return ""
            return opts[i].phrase if i < len(opts) else self.said(key)

        gender = chosen("gender")
        return WizardAnswers(
            name=" ".join(self.said("name").split()),
            content=chosen("content"),
            age=self.said("age"),
            gender=[gender] if gender else [],
            who=self.said("who"),
            start=self.said("story"),
        )

    def card(self) -> Card:
        card = build_card(self.answers())
        card.first_mes = self.said("opening")
        return card

    def empty(self) -> bool:
        return not any(b.text.strip() for b in self.text.values())

    # ── moving ──────────────────────────────────────────────────────────────

    def go(self, to: int) -> None:
        self.at = max(0, min(SAVE, to))
        self.seen.add(self.at)
        self.editing = self.leaving = False
        self.notice = ""
        self.focus()

    def focus(self) -> None:
        if self.typing() and self.question is not None:
            buffer = self.text[self.question.key]
            buffer.cursor_position = len(buffer.text)
            self.app.layout.focus(buffer)
        else:
            self.app.layout.focus(self._list)

    def move(self, step: int) -> None:
        """↑/↓ in a list."""
        q = self.question
        if q is None:
            self.action = (self.action + step) % len(ACTIONS)
            return
        n, i = len(self.rows(q)), self.choice[q.key]
        self.choice[q.key] = (0 if step > 0 else n - 1) if i is None else (i + step) % n
        self.focus()

    def enter(self) -> None:
        q = self.question
        if q is not None:
            if why := self.problem(q):
                self.notice = why
            else:
                self.go(self.at + 1)
            return
        bad = next((i for i, q in enumerate(QUESTIONS) if self.problem(q)), None)
        if bad is None:
            self.app.exit(result=ACTIONS[self.action])
        else:  # there, with the reason
            self.go(bad)
            self.notice = self.problem(QUESTIONS[bad])

    def leave(self) -> None:
        """Esc, Ctrl+C: what was typed isn't thrown away by one key."""
        if self.empty() or self.leaving:
            self.app.exit(result=None)
        else:
            self.leaving, self.notice = True, self.repl.t("form_leave")

    def _typed(self, _: Any) -> None:
        self.editing, self.leaving, self.notice = True, False, ""

    # ── the AI's opening line ───────────────────────────────────────────────

    def write_opening(self) -> None:
        if self.writing is not None and not self.writing.done():
            return
        t, chat = self.repl.t, self.repl.chat
        spec = chat.require_session().model or chat.default_model()
        why = next((p for q in QUESTIONS if (p := self.problem(q))), "")
        if why or not spec:  # an adult's age first: the model is told what the card says
            self.notice = why or t("no_model")
            return
        self.notice = t("ai_writing", field=t("field_first_mes"))
        self.writing = asyncio.ensure_future(self._write_opening(spec))

    async def _write_opening(self, spec: str) -> None:
        buffer, card = self.text["opening"], build_card(self.answers())
        before = buffer.text
        ref = parse_model_ref(spec)
        try:
            provider = self.repl.chat.registry.get(ref.provider)
            text = await generate_field(provider, ref.model, card, "first_mes")
        except (ProviderError, ValueError) as e:
            text, self.notice = "", str(e).split("\n")[0]
        else:
            self.notice = "" if text else self.repl.t("form_nothing_written")
        if text and buffer.text == before:  # else the user wrote one meanwhile
            buffer.save_to_undo_stack()
            buffer.document = Document(text, len(text))
        self.app.invalidate()

    # ── keys ────────────────────────────────────────────────────────────────

    def _keys(self) -> KeyBindings:
        kb = KeyBindings()
        typing = Condition(self.typing)
        long = Condition(lambda: bool(self.question and self.question.long))
        opening = Condition(lambda: bool(self.question and self.question.key == "opening"))

        def bind(*keys: str, **kw: Any) -> Any:
            def add(handler: Any) -> Any:
                for key in keys:
                    kb.add(*key.split(), **kw)(handler)
                return handler

            return add

        @bind("tab")
        def _next(event: KeyPressEvent) -> None:
            self.go(self.at + 1)

        @bind("s-tab")
        def _previous(event: KeyPressEvent) -> None:
            self.go(self.at - 1)

        @bind("right", "d", "D", filter=~typing)
        def _right(event: KeyPressEvent) -> None:
            self.go(self.at + 1)

        @bind("left", "a", "A", filter=~typing)
        def _left(event: KeyPressEvent) -> None:
            self.go(self.at - 1)

        @bind("right", filter=typing)
        def _right_in_text(event: KeyPressEvent) -> None:
            b = event.current_buffer
            if self.editing and b.cursor_position < len(b.text):
                b.cursor_position += 1
            else:
                self.go(self.at + 1)

        @bind("left", filter=typing)
        def _left_in_text(event: KeyPressEvent) -> None:
            b = event.current_buffer
            if self.editing and b.cursor_position > 0:
                b.cursor_position -= 1
            else:
                self.go(self.at - 1)

        @bind("up", filter=typing & ~Condition(self.on_own_words))
        def _up_in_text(event: KeyPressEvent) -> None:
            self.editing = True
            event.current_buffer.cursor_up()

        @bind("down", filter=typing & ~Condition(self.on_own_words))
        def _down_in_text(event: KeyPressEvent) -> None:
            self.editing = True
            event.current_buffer.cursor_down()

        @bind("home", filter=typing)
        def _home(event: KeyPressEvent) -> None:
            self.editing = True
            event.current_buffer.cursor_position = 0

        @bind("up", filter=~typing | Condition(self.on_own_words))
        def _up(event: KeyPressEvent) -> None:
            self.move(-1)

        @bind("down", filter=~typing | Condition(self.on_own_words))
        def _down(event: KeyPressEvent) -> None:
            self.move(1)

        @bind(*"123456789", filter=~typing)
        def _number(event: KeyPressEvent) -> None:
            q, i = self.question, int(event.data) - 1
            if q is not None and i < len(self.rows(q)):
                self.choice[q.key] = i
                self.focus()

        @bind("enter")
        def _enter(event: KeyPressEvent) -> None:
            self.enter()

        @bind("escape enter", filter=typing & long)
        def _newline(event: KeyPressEvent) -> None:
            event.current_buffer.insert_text("\n")

        @bind("c-g", filter=opening)
        def _ai(event: KeyPressEvent) -> None:
            self.write_opening()

        @bind("escape", "c-c")
        def _leave(event: KeyPressEvent) -> None:
            self.leave()

        return kb

    # ── drawing ─────────────────────────────────────────────────────────────

    def width(self) -> int:
        return max(20, min(WIDTH, self.app.output.get_size().columns - 4))

    def wrapped(self, text: str) -> str:
        return textwrap.fill(text, self.width())

    def _build(self) -> Application[str | None]:
        self._list = Window(
            FormattedTextControl(self.choices, focusable=True, show_cursor=False),
            dont_extend_height=True,
        )
        body: list[Any] = [
            Window(FormattedTextControl(self.head), wrap_lines=True, dont_extend_height=True),
            # On the tabs with a list; elsewhere it is empty and has no height.
            ConditionalContainer(
                self._list,
                Condition(lambda: self.question is None or bool(self.question.choices)),
            ),
        ]
        for i, q in enumerate(QUESTIONS):
            entry = Window(
                BufferControl(
                    self.text[q.key], input_processors=[BeforeInput([("class:prompt-arrow", "› ")])]
                ),
                height=Dimension(min=1, max=10),
                wrap_lines=True,
                dont_extend_height=True,
            )
            here = Condition(lambda i=i: self.at == i and self.typing())  # type: ignore[misc]
            body.append(ConditionalContainer(entry, here))
        body.append(
            Window(FormattedTextControl(self.foot), wrap_lines=True, dont_extend_height=True)
        )
        form = HSplit([*body, Window()], width=lambda: Dimension.exact(self.width()))
        app: Application[str | None] = Application(
            layout=Layout(VSplit([Window(), form, Window()]), focused_element=self.text["name"]),
            key_bindings=self._keys(),
            style=self.repl.ptk_style(),
            full_screen=True,
        )
        app.timeoutlen = 0.3  # how long Esc waits to be Alt+Enter
        return app

    def head(self) -> StyleAndTextTuples:
        """The title, the tabs and the question."""
        t, q = self.repl.t, self.question
        title = t("form_title")
        count = f"{self.at + 1} / {SAVE}" if q else ""
        gap = " " * max(1, self.width() - len(title) - len(count))
        out: StyleAndTextTuples = [
            ("", "\n"), ("class:accent", title), ("class:picker.hint", f"{gap}{count}\n\n"),
        ]  # fmt: skip
        column = 0
        for i, tab in enumerate([*(q.key for q in QUESTIONS), "save"]):
            label = t(f"form_{tab}")
            if column + len(label) + 2 > self.width():  # a whole tab goes to the next line
                out.append(("", "\n"))
                column = 0
            column += len(label) + 4
            if i == self.at:
                out.append(("class:picker.selected", f"▸ {label}"))
            else:
                style = "class:picker.item" if i in self.seen else "class:picker.hint"
                out.append((style, f"{self.mark(i)} {label}"))
            out.append(("", "  "))
        name = self.answers().name or t("form_someone")
        if q is None:
            return [*out, ("", "\n\n")]
        out += [
            ("", "\n\n\n"),
            ("class:accent", self.wrapped(t(f"form_{q.key}_q", name=name))),
            ("", "\n"),
        ]
        hint = "age_mature" if q.key == "age" and self.answers().content == "mature" else q.key
        user = self.repl.chat.user_name()
        text = self.wrapped(t(f"form_{hint}_hint", name=name, user=user))
        out.append(("class:picker.hint", text + "\n\n"))
        return out

    def mark(self, i: int) -> str:
        """Answered, wrong, or still open."""
        if i == SAVE or i not in self.seen:
            return "✓" if i < SAVE and i not in self.seen and self.said(QUESTIONS[i].key) else "·"
        if self.problem(QUESTIONS[i]):
            return "!"
        return "✓" if self.shown(QUESTIONS[i]) else "·"

    def choices(self) -> StyleAndTextTuples:
        """The list of a question, or on the last tab every answer and what to do."""
        t, q = self.repl.t, self.question
        out: StyleAndTextTuples = []
        if q is None:
            for each in QUESTIONS:
                label, answer = t(f"form_{each.key}"), self.shown(each) or "—"
                room = self.width() - LABEL_WIDTH - 1
                if len(answer) > room:
                    answer = answer[: room - 1] + "…"
                out.append(("class:picker.hint", f"{label:<{LABEL_WIDTH}}"))
                if why := self.problem(each):
                    out.append(("class:accent", f"! {why}\n"))
                else:
                    out.append(("class:picker.item", f"{answer}\n"))
            out.append(("", "\n"))
            lines, at = [t(f"form_do_{a}") for a in ACTIONS], self.action
        else:
            if not q.choices:
                return []
            lines, chosen = self.rows(q), self.choice[q.key]
            at = -1 if chosen is None else chosen
        for i, line in enumerate(lines):
            style = "class:picker.selected" if i == at else "class:picker.item"
            out.append((style, f"{'▸' if i == at else ' '} {line}" + "\n"))
        return out

    def foot(self) -> StyleAndTextTuples:
        t, q = self.repl.t, self.question
        keys = [t("form_keys_tabs"), t("form_keys_next" if q else "form_keys_do")]
        if q is None or q.choices:
            keys.insert(1, t("form_keys_list"))
        elif not self.editing and self.said(q.key):
            keys.insert(1, t("form_keys_edit"))
        if q is not None and q.key == "opening":
            keys.append(t("form_keys_ai"))
        keys.append(t("form_keys_leave"))
        out: StyleAndTextTuples = [("", "\n"), ("class:accent", f"{self.wrapped(self.notice)}\n\n")]
        return [*out, ("class:picker.hint", self.wrapped(" · ".join(keys)))]

    # ── running ─────────────────────────────────────────────────────────────

    async def run(self) -> str | None:
        """What to do with ``card()``: "start", "save", or None: nothing."""
        panel = self.repl.panel
        try:
            if panel is None:
                return await self.app.run_async()
            # The panel steps aside. (Named here: the setup starts before the panel's app is
            # running, and wouldn't know it as the current one.)
            with set_app(panel.app):
                async with in_terminal():
                    return await self.app.run_async()
        finally:
            if self.writing is not None:
                self.writing.cancel()
            if panel is not None:
                panel.redraw()
