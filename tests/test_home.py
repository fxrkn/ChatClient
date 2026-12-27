"""The home screen: where the app starts when no chat was asked for."""

import asyncio

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from tests.test_panel import until

from chatclient import greetings
from chatclient.app import parse_args, starts_at_home
from chatclient.i18n import COMMAND_DOCS, HOME_DOCS, Translator
from chatclient.paths import resolve_paths
from chatclient.ui.bigtext import FONT, HEIGHT, big_text
from chatclient.ui.home_ui import Home, runnable
from chatclient.ui.repl import LAYOUT_KEY, Repl

DOWN, CTRL_C, CTRL_D = "\x1b[B", "\x03", "\x04"


def make(chat, tmp_path) -> Repl:
    paths = resolve_paths(tmp_path)
    paths.ensure()
    return Repl(chat, Translator(), paths, home=True)


async def start(chat, tmp_path, keys):
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text(keys)
        await asyncio.wait_for(make(chat, tmp_path).run([]), 20)


@pytest.fixture
def two_chats(chat, shipped):
    """An older chat with Alpha about boats, and the latest one, without a character."""
    chat.seed_builtin_characters()
    alpha = chat.store.find_character("alpha")
    old = chat.new_session(model="echo:echo", character_id=alpha.id)
    for s, title in ((old, "Boats"), (chat.new_session(model="echo:echo"), "Tea")):
        chat.store.add_message(s.id, s.head_message_id, "user", f"{title} are on my mind")
        chat.store.update_session(s.id, title=title)
    return old.id, chat.require_session().id


# ── the greeting ─────────────────────────────────────────────────────────────


def test_a_greeting_is_never_said_twice_in_a_row():
    assert {"ChatClient", "Hello!", "Merhaba!"} <= set(greetings.GREETINGS)
    assert len(set(greetings.GREETINGS)) == len(greetings.GREETINGS)
    for g in greetings.GREETINGS:
        assert all(greetings.choose(g) != g for _ in range(30))


def test_every_letter_has_seven_even_rows():
    for char, glyph in FONT.items():
        rows = glyph.split()
        assert len(rows) == HEIGHT and len({len(r) for r in rows}) == 1, char
        assert set(glyph) <= set("#. "), char


@pytest.mark.parametrize("text", greetings.GREETINGS)
def test_every_greeting_is_drawn_big_on_an_ordinary_terminal(text):
    art = big_text(text, 76, 16)
    assert art != [text] and len({len(line) for line in art}) == 1
    assert len(art[0]) <= 76 and len(art) <= 16


def test_big_text_takes_the_size_that_fits():
    large, small = big_text("Hi!", 80, 20), big_text("Hi!", 20, 20)
    assert len(large) == 7 and len(small) == 4 and len(large[0]) == 2 * len(small[0])
    assert big_text("Hi!", 5, 20) == ["Hi!"] and big_text("Привет", 80, 20) == ["Привет"]
    assert big_text("Olá!", 80, 20) == big_text("OLA!", 80, 20)
    assert len(big_text("Hi hi", 30, 20)) == 15  # one line per word stays large


# ── what the screen shows ────────────────────────────────────────────────────


class Screen(DummyOutput):
    size = Size(rows=24, columns=80)

    def get_size(self):
        return self.size


def shown(home) -> str:
    return "".join(text for _, text, *_ in home.render())


def test_the_menu_and_its_lists(chat, tmp_path, two_chats):
    with create_pipe_input() as inp, create_app_session(input=inp, output=Screen()):
        home = Home(make(chat, tmp_path), "Merhaba!")
        labels = [i.label for i in home.pages[0].list.items]
        assert labels == ["Continue", "New", "Chats", "Characters", "Type Command"]
        text = shown(home)
        assert "▸ Continue  Tea" in text and "█" in text and "/help" not in text
        for name, label in (("char", "Characters"), ("new", "New"), ("chats", "Chats")):
            for letter in name:
                home.type(letter)
            assert home.pages[0].list.selected().label == label
        home.type("x")  # no such entry: stays
        assert home.choose() is None and "Boats" in shown(home) and "Tea" in shown(home)
        home.type("boa")
        assert "Tea" not in shown(home)
        assert home.choose().to == two_chats[0]
        for size in (Size(rows=10, columns=30), Size(rows=60, columns=220)):
            Screen.size = size
            lines = shown(home).split("\n")
            if size.rows > 20:
                assert max(map(len, lines)) <= size.columns and len(lines) <= size.rows
        Screen.size = Size(rows=24, columns=80)


def test_only_what_there_is(chat, tmp_path):
    with create_pipe_input() as inp, create_app_session(input=inp, output=Screen()):
        home = Home(make(chat, tmp_path), "Hello!")
        assert [i.label for i in home.pages[0].list.items] == ["New", "Characters", "Type Command"]


# ── the command line ─────────────────────────────────────────────────────────


def test_every_home_command_exists():
    known = {d.command.split()[0] for d in COMMAND_DOCS}
    assert {d.command.split()[0] for d in HOME_DOCS} <= known
    assert runnable("/model") and runnable("/MODEL echo:echo") and runnable("/import a b.zip")
    for line in ("/import", "/search tea", "/export", "/char delete", "/undo", "/", ""):
        assert runnable(line) is None, line


def test_the_command_line(chat, tmp_path, two_chats):
    with create_pipe_input() as inp, create_app_session(input=inp, output=Screen()):
        home = Home(make(chat, tmp_path), "Hello!")
        home.type("/")
        shape = [len(line) for line in shown(home).split("\n")]
        assert "/new [name]" in shown(home) and max(shape) <= 80 and len(shape) <= 24
        for letter in "imp":
            home.type(letter)
        assert "/import <file>" in shown(home) and "/new" not in shown(home)
        assert len(shown(home).split("\n")) == len(shape)  # nothing jumps while typing
        assert home.choose() is None and home.pages[-1].line == "/import "  # a file is missing
        home.type("a.zip")
        assert home.choose().to == "/import a.zip"
        home.pages[-1].set("/undo")
        assert "/undo works in a chat" in shown(home) and home.choose() is None
        home.pages[-1].set("/zzz")
        assert "No such command" in shown(home) and home.choose() is None
        home.pages[-1].set("/chats boats")
        assert home.choose().to == two_chats[0]
        home.pages[-1].set("/chats")
        assert home.choose() is None and "Boats" in shown(home) and "Tea" in shown(home)


@pytest.mark.parametrize("layout", ["inline", "panel"])
async def test_a_command_runs_and_comes_back_home(chat, tmp_path, capsys, two_chats, layout):
    chat.store.kv_set(LAYOUT_KEY, layout)
    chat.store.kv_set(f"draft:{two_chats[1]}", "tea draft")
    await start(chat, tmp_path, "/theme nord\r" + "\r" + CTRL_D)  # run, Home, leave
    out = capsys.readouterr().out
    assert "Theme: nord" in out and "Tea" not in out  # no chat was shown
    assert chat.store.kv_get(f"draft:{two_chats[1]}") == "tea draft"


async def test_another_command_and_quit(chat, tmp_path, capsys, two_chats):
    await start(chat, tmp_path, "/theme nord\r" + DOWN + "\r" + "config\r" + "\r" + "/quit\r")
    assert "logs:" in capsys.readouterr().out


async def test_a_failing_command_says_why_and_comes_back(chat, tmp_path, capsys, two_chats):
    await start(chat, tmp_path, "/import nowhere.zip\r" + "\r" + CTRL_D)
    assert "Could not import" in capsys.readouterr().out


async def test_home_from_a_chat(chat, tmp_path, capsys, two_chats):
    await start(chat, tmp_path, "\r" + "/home\r" + "chats\rboats\r" + "hello\r/quit\r")
    assert chat.require_session().id == two_chats[0]
    assert chat.last_user_message().content == "hello"


async def test_home_from_the_panel(chat, tmp_path, monkeypatch, two_chats):
    chat.store.kv_set(LAYOUT_KEY, "panel")
    repl = make(chat, tmp_path)
    repl.home = False
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        task = asyncio.ensure_future(repl.run([]))
        await until(lambda: repl.panel is not None and not repl.panel.is_busy())
        inp.send_text("/home\r")
        await until(lambda: repl.panel is None)
        inp.send_text(CTRL_D)
        await asyncio.wait_for(task, 10)


# ── from start to chat ───────────────────────────────────────────────────────


def test_home_only_when_nothing_was_asked_for():
    assert starts_at_home(parse_args([]))
    for args in (["-n"], ["-s", "3"], ["-c", "ada"], ["-m", "echo:echo"]):
        assert not starts_at_home(parse_args(args))


@pytest.mark.parametrize("layout", ["inline", "panel"])
async def test_continue_and_choosing_by_name(chat, tmp_path, two_chats, layout):
    chat.store.kv_set(LAYOUT_KEY, layout)
    chat.store.kv_set(f"draft:{two_chats[0]}", "half a line")
    chat.store.kv_set(f"draft:{two_chats[1]}", "tea draft")
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        repl = make(chat, tmp_path)
        inp.send_text("\r")
        await repl.home_screen()
        assert chat.require_session().id == two_chats[1] and repl.running
        inp.send_text("chats\rboats\r")
        await repl.home_screen()
        assert chat.require_session().id == two_chats[0] and repl.load_draft() == "half a line"
    assert chat.store.kv_get(f"draft:{two_chats[1]}") == "tea draft"


async def test_the_chosen_chat_opens_and_can_be_answered(chat, tmp_path, capsys, two_chats):
    await start(chat, tmp_path, DOWN + DOWN + "\r" + "boats\r" + "hello\r/quit\r")
    assert chat.require_session().id == two_chats[0]
    assert chat.last_user_message().content == "hello"
    out = capsys.readouterr().out
    assert "Boats are on my mind" in out and "Tea are" not in out


async def test_new_and_characters(chat, tmp_path, two_chats):
    alpha = chat.store.find_character("alpha").id
    count = len(chat.store.list_sessions())
    await start(chat, tmp_path, "new\r" + CTRL_C + "new\ralpha\r/quit\r")  # back, then again
    assert chat.require_session().character_id == alpha
    assert len(chat.store.list_sessions()) == count + 1
    await start(chat, tmp_path, "characters\ralpha\rboats\r/quit\r")
    assert chat.require_session().id == two_chats[0]
    await start(chat, tmp_path, "characters\rbeta\r\r/quit\r")
    assert chat.character().name == "Beta"
    await start(chat, tmp_path, "new\rplain\r/quit\r")
    assert chat.character() is None and chat.history() == []


async def test_a_new_character_cancelled_comes_back_here(chat, tmp_path, two_chats):
    await start(chat, tmp_path, "characters\rnew char\r" + CTRL_C + "\r/quit\r")
    assert chat.require_session().id == two_chats[1]


async def test_leaving(chat, tmp_path, capsys, two_chats):
    for keys in (CTRL_D, CTRL_C, "chats\r" + CTRL_D):
        await start(chat, tmp_path, keys)
    assert "Tea" not in capsys.readouterr().out


async def test_the_very_first_chat_is_not_made_twice(chat, tmp_path):
    await start(chat, tmp_path, "new\rhello\r/quit\r")
    assert chat.last_user_message().content == "hello"
    assert len(chat.store.list_sessions()) == 1
