"""The screen a new character is made on."""

import asyncio

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from tests.test_panel import make_repl, until

from chatclient.characters import card_content
from chatclient.i18n import STRINGS
from chatclient.providers.base import ProviderError, StreamEvent
from chatclient.providers.echo import EchoProvider
from chatclient.ui.char_form import QUESTIONS, SAVE, CharacterForm

UP, DOWN, RIGHT, LEFT = "\x1b[A", "\x1b[B", "\x1b[C", "\x1b[D"
HOME, BACK_TAB, AI, CTRL_C = "\x1b[H", "\x1b[Z", "\x07", "\x03"


class Screen(DummyOutput):
    size = Size(rows=30, columns=100)

    def get_size(self):
        return self.size


async def fill(chat, tmp_path, keys):
    """The form after these keys, and how it ended."""
    with create_pipe_input() as inp, create_app_session(input=inp, output=Screen()):
        form = CharacterForm(make_repl(chat, tmp_path))
        inp.send_text(keys)
        return form, await asyncio.wait_for(form.run(), 10)


def text(form) -> str:
    return "".join(f[1] for part in (form.head, form.choices, form.foot) for f in part())


@pytest.fixture
def form(chat, tmp_path):
    with create_pipe_input() as inp, create_app_session(input=inp, output=Screen()):
        yield CharacterForm(make_repl(chat, tmp_path))


def test_every_question_is_in_view_from_the_start(form):
    assert {f"form_{q.key}{end}" for q in QUESTIONS for end in ("", "_q", "_hint")} <= set(STRINGS)
    shown = text(form)
    assert "1 / 7" in shown and "▸ Name" in shown
    for q in QUESTIONS[1:]:
        assert f"· {STRINGS[f'form_{q.key}']}" in shown
    form.text["name"].text = "Lena"
    form.go(2)
    assert "3 / 7" in text(form) and "✓ Name" in text(form) and "How old is Lena?" in text(form)
    tabs = next(line for line in text(form).split("\n") if "▸" in line)
    assert len(tabs.rstrip()) <= 80


async def test_answers_become_a_card(chat, tmp_path):
    keys = "Theo\r\r40\r" + DOWN + "\r" + "a fisherman\r" + "a pier at dawn\r" + "Hi.\r\r"
    form, done = await fill(chat, tmp_path, keys)
    card = form.card()
    assert done == "start" and (card.name, card.first_mes) == ("Theo", "Hi.")
    assert card.description == "{{char}} is a 40-year-old man. A fisherman."
    assert card.scenario == "A pier at dawn." and card_content(card) == "standard"


async def test_going_back_and_changing_an_answer(chat, tmp_path):
    # name, type, age; ← ← ← shows the name again; typing changes it; → at its end goes on
    keys = "Lena\r\r28" + BACK_TAB + "a" + "h" + HOME + "Mag" + "\t\t\t\t\t\t\t" + "\r"
    form, _ = await fill(chat, tmp_path, keys)
    assert form.card().name == "MagLenah" and "28-year-old" in form.card().description


async def test_arrows_move_in_the_text_only_while_it_is_edited(chat, tmp_path):
    keys = "Lena" + LEFT + "x" + RIGHT + RIGHT + RIGHT + RIGHT + LEFT  # Lenxa; type, age, type
    keys += LEFT + LEFT + RIGHT + "\t" * 6 + "\r"  # name: not being edited, so ← and → go on
    form, done = await fill(chat, tmp_path, keys)
    assert form.card().name == "Lenxa" and done == "start"


async def test_gender_in_own_words_and_by_number(chat, tmp_path):
    form, _ = await fill(chat, tmp_path, "X\r\r\r" + UP + "android\r" + "\t\t\t\r")
    assert form.card().description == "{{char}}: android."
    form, _ = await fill(chat, tmp_path, "X\r\r\r" + "2" + "d" + "\t\t\t\r")
    assert form.card().description == "{{char}}: woman."


async def test_nothing_is_saved_without_a_name_or_an_adult_age(chat, tmp_path):
    # Mature with 16: Enter stays there; Save leads back to it
    keys = "\r" + "Kai\r" + "2\r" + "16\r" + "\t\t\t\t\t" + "\r"
    keys += "\x7f\x7f" + "31\r" + "\t\t\t\t" + "\r"
    form, done = await fill(chat, tmp_path, keys)
    assert done == "start" and card_content(form.card()) == "mature"
    assert form.card().description == "{{char}} is a 31-year-old person."


def test_the_last_tab_shows_every_answer_and_what_is_wrong(form):
    form.text["name"].text, form.text["who"].text = "Kai", "runs a bar " * 20
    form.choice["content"] = 1
    form.go(SAVE)
    shown = text(form)
    assert "Kai" in shown and "Mature (18+)" in shown and "…" in shown
    assert "! A mature character needs an age" in shown and "Save and start chatting" in shown
    form.enter()
    assert form.question.key == "age" and "18 or older" in form.notice


async def test_one_esc_doesnt_throw_answers_away(chat, tmp_path):
    form, done = await fill(chat, tmp_path, "Kai" + CTRL_C + "ra" + CTRL_C + CTRL_C)
    assert done is None and form.said("name") == "Kaira"
    _, done = await fill(chat, tmp_path, CTRL_C)  # nothing typed: at once
    assert done is None


async def test_the_ai_writes_the_opening_only_when_asked(chat, tmp_path, monkeypatch):
    asked = []

    async def writer(self, model, messages, params):
        asked.append(messages[-1].content)
        if len(asked) == 3:
            raise ProviderError("busy")
        yield StreamEvent(text=f"*Waves.* {len(asked)}")

    monkeypatch.setattr(EchoProvider, "stream_chat", writer)
    with create_pipe_input() as inp, create_app_session(input=inp, output=Screen()):
        form = CharacterForm(make_repl(chat, tmp_path))
        task = asyncio.ensure_future(form.run())
        inp.send_text("Mo\r2\r" + "\t\t\t\t" + AI)  # mature without an age: not sent
        await until(lambda: "18 or older" in form.notice)
        assert asked == []
        form.text["age"].text = "30"
        inp.send_text(AI)
        await until(lambda: form.said("opening") == "*Waves.* 1")
        inp.send_text(AI)
        await until(lambda: form.said("opening") == "*Waves.* 2")
        inp.send_text(AI)
        await until(lambda: "busy" in form.notice)
        assert form.said("opening") == "*Waves.* 2" and "Mo" in asked[0]
        inp.send_text("\r\r")
        assert await asyncio.wait_for(task, 5) == "start"


async def test_a_small_terminal(chat, tmp_path, monkeypatch):
    monkeypatch.setattr(Screen, "size", Size(rows=16, columns=40))
    form, done = await fill(chat, tmp_path, "Mo" + "\t" * 7 + "\r")
    assert done == "start" and form.width() == 36
