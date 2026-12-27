"""/export all, /import of such a file, /delete all and /delete chats."""

import json
import zipfile

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from tests.test_library import open_home, say
from tests.test_panel import until
from tests.test_panel_flows import answer, flat, running_panel

from chatclient.characters import Card
from chatclient.i18n import Translator
from chatclient.library import BACKUP_FILE, NOTES_FILE, Library
from chatclient.memory.notes import NoteStore, Scope
from chatclient.paths import resolve_paths
from chatclient.providers.echo import EchoProvider
from chatclient.storage import Store
from chatclient.ui.repl import Repl


@pytest.fixture
async def full(tmp_path, monkeypatch):
    """Lena with two chats (one private), a note and a picture; a persona; a plain chat."""
    monkeypatch.setattr(EchoProvider, "delay", 0.0)
    lib, store, chat = open_home(tmp_path / "data")
    lena = store.add_character("ai", Card(name="Lena"))
    chat.new_session(model="echo:echo", character_id=lena.id)
    chat.set_persona(Card(name="Sam"))
    await say(chat, "the boat is blue")
    s = chat.require_session()
    NoteStore(store).add(Scope(s.uuid, lena.id), "The boat is blue")
    lib.write_memory(store, lena)
    images = lib.folder(lena) / "images"
    images.mkdir()
    (images / "one.png").write_bytes(b"picture")
    chat.new_session(model="echo:echo", character_id=lena.id)
    await say(chat, "a secret")
    chat.set_private(True)
    chat.new_session(model="echo:echo")
    await say(chat, "plain words")
    yield tmp_path / "data", lib, store, chat
    store.close()


def said(store) -> list[str]:
    rows = store.conn.execute("SELECT content FROM messages WHERE role = 'user' ORDER BY content")
    return [r[0] for r in rows]


def notes(store) -> list[str]:
    return [r[0] for r in store.conn.execute("SELECT text FROM notes")]


SAID = ["a secret", "plain words", "the boat is blue"]


async def test_a_backup_restores_everything_elsewhere(full, tmp_path):
    root, lib, store, _chat = full
    path = lib.export_all(store, root / "exports")
    assert lib.export_all(store, root / "exports") != path  # never over an earlier one
    _lib, there, _ = open_home(tmp_path / "there")
    got = _lib.import_path(there, path)
    assert (got.kind, got.characters, got.chats, got.skipped) == ("backup", 2, 3, 0)
    assert said(there) == SAID and notes(there) == ["The boat is blue"]
    assert [s.private for s in there.all_sessions()].count(True) == 1
    lena = there.find_character("Lena")
    assert (_lib.folder(lena) / "images" / "one.png").read_bytes() == b"picture"
    assert all(s.log_size == _lib.chat_path(there, s).stat().st_size for s in there.all_sessions())
    again = _lib.import_path(there, path)
    assert (again.characters, again.chats, again.skipped) == (0, 0, 5)
    assert said(there) == SAID and notes(there) == ["The boat is blue"]
    there.close()


async def test_a_backup_brings_back_only_what_is_missing(full):
    root, lib, store, chat = full
    path = lib.export_all(store, root / "exports")
    lena = store.find_character("Lena")
    boat = next(s for s in store.all_sessions() if s.character_id == lena.id and not s.private)
    chat.delete_session(boat.id)
    store.update_character(lena.id, Card(name="Lena", description="changed since"))
    assert notes(store) == []
    got = lib.import_path(store, path)
    assert (got.characters, got.chats) == (0, 1)
    assert said(store) == SAID and notes(store) == ["The boat is blue"]
    assert store.find_character("Lena").card.description == "changed since"


async def test_nothing_in_a_backup_lands_outside_our_folders(full, tmp_path):
    _root, lib, store, _chat = full
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr(BACKUP_FILE, json.dumps({"backup": 1}))
        z.writestr("characters/Kai/card.json", json.dumps({"name": "Kai"}))
        for name in ("characters/Kai/../../../out.txt", "/out.txt", "C:/out.txt", "out.txt"):
            z.writestr(name, "x")
    assert lib.import_path(store, bad).characters == 1
    assert store.find_character("Kai") and not list(tmp_path.rglob("out.txt"))


async def test_delete_all_leaves_nothing_and_nothing_comes_back(full):
    root, lib, store, chat = full
    path = lib.export_all(store, root / "exports")
    store.kv_set("draft:1", "half a sentence")
    store.kv_set("ui_theme", "mono")
    assert chat.delete_all(characters=True) == []
    assert path.is_file() and store.kv_get("ui_theme") == "mono"
    Library(root).sync(store)  # the next start
    assert store.all_characters() == [] and said(store) == [] and notes(store) == []
    assert len(store.all_sessions()) == 1 and chat.history() == []
    assert store.kv_get("draft:1") is None and chat.persona() is None
    assert b"the boat is blue" not in (root / "index.db").read_bytes()
    lib.import_path(store, path)
    assert said(store) == SAID


async def test_delete_chats_keeps_the_characters(full):
    root, lib, store, chat = full
    assert chat.delete_all(characters=False) == []
    lena = store.find_character("Lena")
    assert lena is not None and chat.persona().name == "Sam"
    assert (lib.folder(lena) / "images" / "one.png").is_file()
    Library(root).sync(store)
    assert said(store) == [] and notes(store) == []
    assert (lib.folder(lena) / NOTES_FILE).read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("restart", [False, True])
def test_a_very_long_chat_can_be_deleted(tmp_path, restart):
    root = tmp_path / "data"
    lib, store, chat = open_home(root)
    s = store.create_session("echo:echo", "long")
    parent = None
    with store.tx():
        for i in range(1200):  # SQLite follows at most 1000 deletions from one to the next
            parent = store.conn.execute(
                "INSERT INTO messages(session_id, parent_id, role, content, created_at, "
                "local_day, uuid) VALUES (?, ?, 'user', 'x', '2026-01-01', '2026-01-01', ?)",
                (s.id, parent, f"m{i}"),
            ).lastrowid
    if restart:  # its file is gone: start-up drops it
        lib.chat_path(store, s).unlink()
        Library(root).sync(store)
    else:
        chat.delete_session(s.id)
    assert store.get_session(s.id) is None
    store.close()


# ── the commands ─────────────────────────────────────────────────────────────


async def type_in(chat, root, *lines):
    paths = resolve_paths(root)
    paths.ensure()
    repl = Repl(chat, Translator(), paths)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text("".join(f"{line}\r" for line in lines) + "\x04")
        await repl.run([])


@pytest.mark.parametrize("what", ["all", "chats"])
async def test_the_words_must_be_typed(full, capsys, what):
    root, _lib, store, chat = full
    await type_in(chat, root, f"/delete {what}", "y")  # Ctrl+D at the end quits
    assert said(store) == SAID


async def test_the_panel_starts_over_after_delete_chats(full, monkeypatch):
    root, _lib, store, chat = full
    async with running_panel(chat, root, monkeypatch) as (view, _repl, send):
        assert "plain words" in flat(view)
        await send("/delete chats")
        await answer(view, send, "delete chats")
        await until(lambda: not view.is_busy())
        assert "plain words" not in flat(view) and "Deleted 3" in flat(view)
        assert said(store) == [] and store.find_character("Lena")


async def test_export_delete_and_import_by_command(full, capsys):
    root, _lib, store, chat = full
    await type_in(chat, root, "/export all", "/delete all", "delete all")
    assert said(store) == [] and store.all_characters() == []
    assert "plain" not in (root / "input_history.txt").read_text(encoding="utf-8")
    (path,) = (root / "exports").glob("*.zip")
    await type_in(chat, root, f"/import {path}")
    assert said(store) == SAID and chat.default_persona().name == "Sam"
    out = capsys.readouterr().out
    assert "Restored 2" in out and "Deleted 2" in out


async def test_deleting_a_character_takes_its_chats_along(full):
    root, lib, store, chat = full
    lena = store.find_character("Lena")
    folder = lib.folder(lena)
    chat.open_session(chat.chats_with(lena)[-1].id)
    chat.delete_character(lena)
    assert said(store) == ["plain words"] and notes(store) == [] and not folder.exists()
    assert chat.history()[0].content == "plain words"  # the other chat is open
    Library(root).sync(store)
    assert said(store) == ["plain words"]


async def test_char_delete_asks_and_means_the_current_character(full, capsys):
    root, _lib, store, chat = full
    await type_in(chat, root, "/char delete")  # nobody in this chat
    assert "will be deleted" not in capsys.readouterr().out
    chat.open_session(chat.chats_with(store.find_character("Lena"))[0].id)
    await type_in(chat, root, "/char delete", "")  # Enter alone: Cancel
    out = " ".join(capsys.readouterr().out.split())
    assert "Lena and all 2 chat(s)" in out and "/char export Lena" in out
    assert "/export all" in out and said(store) == SAID  # one of them is private
    await type_in(chat, root, "/char delete", "\x1b[B")  # the second choice
    assert store.find_character("Lena") is None and said(store) == ["plain words"]


async def test_char_delete_in_the_panel(full, monkeypatch):
    root, _lib, store, chat = full
    async with running_panel(chat, root, monkeypatch) as (view, _repl, send):
        await send("/char delete Lena")
        await until(lambda: bool(view.question))
        send.raw("\x1b[B\r")
        await until(lambda: not view.is_busy())
        assert store.find_character("Lena") is None
        assert "plain words" in flat(view)  # another chat was open: it stays on screen


def test_a_store_without_files_can_be_wiped(tmp_path):
    store = Store(tmp_path / "x.db")
    store.add_character("ai", Card(name="Kai"))
    store.wipe(characters=True)
    assert store.all_characters() == []
    store.close()
