"""The chat screen holds the story; what commands print is shown beside it and goes away."""

import asyncio
import sys

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.styles import Style

from chatclient.core.chat import TurnResult
from chatclient.providers.base import ProviderError
from chatclient.ui.panel import ChatLog
from chatclient.ui.reader import Page, is_long, plain, read
from test_panel import make_repl, until
from test_panel_flows import running_panel


def story(view):
    return " ".join(plain(view.log.text).split())


async def test_a_short_answer_shows_above_the_input_and_goes_away(chat, tmp_path, monkeypatch):
    async with running_panel(chat, tmp_path, monkeypatch) as (view, repl, send):
        await send("/note Lena leads")
        await until(lambda: chat.note() and not view.is_busy())
        assert "Lena leads" not in view.toolbar().value  # it has a line of its own
        await send("/rename Night shift")
        await until(lambda: "Night shift" in view._notice_text() and not view.is_busy())
        assert view.page is None and "/rename" not in story(view)
        assert view._notice_timer is not None  # it goes by itself…
        await send("/nonsense")
        await until(lambda: "Unknown command" in view._notice_text() and not view.is_busy())
        assert view._notice_timer is None  # …a warning waits for the next line
        await send("hello")
        await until(lambda: "hello" in story(view) and not view.is_busy())
        assert view._notice_text() == "" and "Unknown" not in story(view)
        assert repl.panel is view


async def test_a_long_answer_is_a_page_and_esc_goes_back(chat, tmp_path, monkeypatch):
    async with running_panel(chat, tmp_path, monkeypatch) as (view, _repl, send):
        await send("hello there")
        await until(lambda: "hello there" in story(view) and not view.is_busy())
        before = view.log.text
        await send("/help all")
        await until(lambda: view.page is not None and not view.is_busy())
        assert "› /help all" in plain(view.page.lines[0])
        assert "/help all" in "".join(f[1] for f in view._visible()[0])  # read from the top
        send.raw("\x1b[B\x1b[B")
        await until(lambda: view.page.top == 2)
        view.scroll_by(10**6)
        assert view.page.top == 0
        view.scroll_by(-(10**6))
        assert view.page.top == view.page.last_top(*view._page_size()) > 0
        send.raw("\x1b")
        await until(lambda: view.page is None)
        assert view.log.text == before
        assert "hello there" in "".join(f[1] for f in view._visible()[0])
        await send("/help all")
        await until(lambda: view.page is not None and not view.is_busy())
        await send("back to it")  # writing on closes it too
        await until(lambda: "back to it" in story(view) and not view.is_busy())
        assert view.page is None


async def test_prompt_page_has_the_numbers_the_chat_no_longer_shows(chat, tmp_path, monkeypatch):
    async with running_panel(chat, tmp_path, monkeypatch) as (view, _repl, send):
        await send("hello")
        await until(lambda: "in context" in story(view) and not view.is_busy())
        assert "tok" not in story(view)
        await send("/prompt")
        await until(lambda: view.page is not None and not view.is_busy())
        assert "The last reply:" in plain("\n".join(view.page.lines))


async def test_a_new_version_takes_the_place_of_the_old_one(chat, tmp_path, monkeypatch):
    async with running_panel(chat, tmp_path, monkeypatch) as (view, _repl, send):
        await send("hello")
        await until(lambda: "in context" in story(view) and not view.is_busy())
        await send("/regen")
        await until(lambda: "‹ 2/2 ›" in story(view) and not view.is_busy())
        assert story(view).count("in context") == 1
        await send("/prev")
        await until(lambda: "‹ 1/2 ›" in story(view) and not view.is_busy())
        assert story(view).count("in context") == 1
        await send("/undo")
        await until(lambda: "hello" not in story(view) and not view.is_busy())
        assert "Removed 2" in plain(view._notice_text())


async def test_a_failed_new_version_leaves_the_old_one_on_screen(chat, tmp_path, monkeypatch):
    async with running_panel(chat, tmp_path, monkeypatch) as (view, _repl, send):
        await send("hello")
        await until(lambda: "in context" in story(view) and not view.is_busy())

        async def broken(*a, **k):
            raise ProviderError("the service is down")
            yield

        monkeypatch.setattr(chat, "regenerate", broken)
        await send("/regen")
        await until(lambda: "service is down" in view._notice_text() and not view.is_busy())
        assert story(view).count("in context") == 1


async def test_an_edited_message_replaces_the_old_one(chat, tmp_path, monkeypatch):
    async with running_panel(chat, tmp_path, monkeypatch) as (view, _repl, send):
        await send("first words")
        await until(lambda: "in context" in story(view) and not view.is_busy())
        await send("/edit")
        await until(lambda: bool(view.question))
        await send(" and more")
        await until(lambda: "and more" in story(view) and not view.is_busy())
        assert story(view).count("in context") == 1
    assert chat.history()[0].content == "first words and more"


async def test_ooc_steps_back_and_is_shown_as_it_is_sent(chat, tmp_path, monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    async with running_panel(chat, tmp_path, monkeypatch) as (view, repl, send):
        await send("/ooc slow down")
        await until(lambda: "in context" in story(view) and not view.is_busy())
        assert "(OOC: slow down)" in story(view)
        theme = repl.theme
        log = ChatLog()
        monkeypatch.setattr(sys, "stdout", log)
        repl.write_message("Sam", theme.user, '(OOC: "slow" *down*)')
        monkeypatch.setattr(sys, "stdout", view.log)
        from chatclient.theme import ansi

        assert ansi(theme.dim) in log.text and ansi(theme.speech) not in log.text


async def test_the_bar_and_the_active_note(chat, tmp_path):
    repl = make_repl(chat, tmp_path)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        assert "full" not in repl.bar() and repl.note_line() == ""
        result = TurnResult()
        async for _ in chat.send("hello " * 200, result):
            pass
        assert chat.last_reply().meta["full"] == result.full > 0
        assert f"{result.full}% full" in repl.bar() and "#" not in repl.bar().split("·", 1)[1]
        chat.set_note("Lena <leads>\nfor now " + "x" * 200)
        line = repl.note_line()
        assert line.startswith("note: Lena <leads> for now") and line.endswith("…")
        assert "&lt;leads&gt;" in repl.toolbar().value


def test_what_is_long():
    assert not is_long("one\ntwo\nthree\n", 40)
    assert is_long("one\ntwo\nthree\nfour", 40)
    assert is_long("x" * 200, 40)
    page = Page("\n".join(["x" * 30] * 10))
    page.move(1000, 10, 6)  # each line takes three rows
    assert page.top == 8


@pytest.mark.parametrize("key", ["\x1b", "q", "\r"])
async def test_the_reader_closes(key):
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text("\x1b[B" + key)
        await asyncio.wait_for(read("a\nb\nc\nd", "hint", Style([])), 5)


async def test_one_column_long_answers_open_the_reader(chat, tmp_path, monkeypatch, capsys):
    repl = make_repl(chat, tmp_path)
    pages = []

    async def reader(text, *a):
        pages.append(plain(text))

    monkeypatch.setattr("chatclient.ui.repl.read", reader)
    monkeypatch.setattr(repl, "can_page", lambda: True)
    await repl.run_command("/help all")
    assert "/layout" in pages[0] and "/layout" not in capsys.readouterr().out
    await repl.run_command("/search nothing")
    assert len(pages) == 1 and repl.t("no_results") in capsys.readouterr().out
    assert repl.only_reads("/memory list") and not repl.only_reads("/memory add x")
    assert not repl.only_reads("/set temperature 1") and not repl.only_reads("/char new")


def on_screen(view):
    """The rows of the chat area as they are drawn."""
    screen = view.app.renderer.last_rendered_screen
    rows, width = view._page_size()[1], view.chat_width()
    return [
        "".join(screen.data_buffer[y][x].char for x in range(width)).strip() for y in range(rows)
    ]


async def test_scrolling_stops_at_the_first_line_with_a_full_screen(chat, tmp_path, monkeypatch):
    async with running_panel(chat, tmp_path, monkeypatch) as (view, _repl, _send):
        view.log.clear()
        view.scroll_by(5)  # nothing there: nothing to scroll
        assert view.scroll == 0
        view.log.write("\n".join(f"line {i}" for i in range(100)))
        view.scroll_by(10**6)
        await until(lambda: on_screen(view)[0] == "line 0")
        assert all(on_screen(view))  # full to the last row
        view.scroll_by(-1)  # and the first step down moves at once
        await until(lambda: on_screen(view)[0] == "line 1")
        view.log.clear()
        view.log.write("one\ntwo")  # shorter than the screen: it stays where it is
        view.scroll_by(3)
        await until(lambda: on_screen(view)[:2] == ["one", "two"])
        assert view.scroll == 0
