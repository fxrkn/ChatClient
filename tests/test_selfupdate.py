"""--update, --uninstall and the news of a new version on the home screen."""

import subprocess
import sys

import httpx
import pytest
import respx
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input

from chatclient import __version__, selfupdate
from chatclient.app import main
from chatclient.keys import KeyStore
from chatclient.paths import resolve_paths
from chatclient.ui.home_ui import Home
from test_home import Screen, make, shown


@pytest.fixture
def as_tool(monkeypatch):
    monkeypatch.setattr(selfupdate, "installed_as_tool", lambda: True)


@pytest.fixture
def started(monkeypatch):
    """What would have been started after the app is closed."""
    actions = []
    monkeypatch.setattr(selfupdate, "after_exit", actions.append)
    monkeypatch.setattr(selfupdate.os, "execvp", lambda f, a: actions.append(" ".join(a)))
    monkeypatch.setattr(selfupdate.os, "execv", lambda f, a: actions.append(" ".join(a)))
    monkeypatch.setattr(selfupdate, "find_uv", lambda: "uv")
    return actions


@respx.mock
async def test_a_new_version_is_told_on_the_home_screen_once_a_day(chat, tmp_path, as_tool):
    route = respx.get(selfupdate.VERSION_URL).mock(
        return_value=httpx.Response(200, text='"""x"""\n\n__version__ = "99.1.0"\n')
    )
    await selfupdate.look(chat.store)
    await selfupdate.look(chat.store)
    assert route.call_count == 1 and selfupdate.newer(chat.store) == "99.1.0"
    with create_pipe_input() as inp, create_app_session(input=inp, output=Screen()):
        home = Home(make(chat, tmp_path), "Hello!")
        assert "99.1.0" in shown(home) and "chatclient --update" in shown(home)
        home.type("/")
        assert "99.1.0" not in shown(home)


@respx.mock
async def test_no_news_is_no_problem(chat, tmp_path, as_tool):
    respx.get(selfupdate.VERSION_URL).mock(side_effect=httpx.ConnectError("offline"))
    await selfupdate.look(chat.store)
    assert selfupdate.newer(chat.store) == ""
    chat.store.kv_set(selfupdate.LATEST_KEY, __version__)
    assert selfupdate.newer(chat.store) == ""


@respx.mock
async def test_a_copy_run_from_source_never_asks(chat):
    route = respx.get(selfupdate.VERSION_URL)
    await selfupdate.look(chat.store)
    chat.store.kv_set(selfupdate.LATEST_KEY, "99.0")
    assert not route.called and selfupdate.newer(chat.store) == ""


def test_versions_are_compared_as_numbers():
    assert selfupdate.numbers("0.10.0") > selfupdate.numbers("0.9.3")


def test_from_source_nothing_is_done(tmp_path, started, capsys):
    assert main(["--home", str(tmp_path), "--update"]) == 1
    assert main(["--home", str(tmp_path), "--uninstall"]) == 1
    assert started == [] and "source folder" in capsys.readouterr().out


def test_update_runs_the_install_script(tmp_path, as_tool, started):
    main(["--home", str(tmp_path / "x"), "--update"])
    assert "install." in started[0] and not (tmp_path / "x").exists()


def fill(tmp_path):
    paths = resolve_paths(tmp_path)
    paths.ensure()
    for name in ("characters/Lena/card.json", "exports/all.zip", "holiday.jpg", "chatclient.db",
                 "chatclient.db.bak-old", "config.toml", "logs/chatclient.log"):  # fmt: skip
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("", encoding="utf-8")
    KeyStore(paths.key_file).save("openrouter", "sk-test")


def names(folder):
    return sorted(p.name for p in folder.iterdir())


@pytest.mark.parametrize("answer", ["", "yes", KeyboardInterrupt, EOFError])
def test_uninstall_keeps_the_data_unless_told(
    tmp_path, as_tool, started, monkeypatch, fake_keychain, answer
):
    def reply(_):
        if isinstance(answer, str):
            return answer
        raise answer

    fill(tmp_path)
    before = names(tmp_path)
    monkeypatch.setattr("builtins.input", reply)
    main(["--home", str(tmp_path), "--uninstall"])
    assert names(tmp_path) == before and fake_keychain
    assert len(started) == (1 if answer in ("", EOFError) else 0)


def test_uninstall_can_delete_what_is_the_apps(
    tmp_path, as_tool, started, monkeypatch, fake_keychain
):
    fill(tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: " Delete  ALL ")
    main(["--home", str(tmp_path), "--uninstall"])
    assert names(tmp_path) == ["exports", "holiday.jpg"]  # not ours to delete
    assert fake_keychain == {} and "tool uninstall chatclient" in started[0]


def test_what_cannot_be_deleted_stops_the_uninstall(tmp_path, as_tool, started, monkeypatch):
    fill(tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "delete all")

    def locked(*a, **k):
        raise PermissionError("in use")

    monkeypatch.setattr(selfupdate.shutil, "rmtree", locked)
    assert main(["--home", str(tmp_path), "--uninstall"]) == 1
    assert started == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_windows_waits_until_the_app_is_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(selfupdate.sys, "prefix", str(tmp_path / "it's here"))
    script = selfupdate.waiting_script("throw 'told'")
    done = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True
    )
    assert "told" in done.stdout and not done.stderr
