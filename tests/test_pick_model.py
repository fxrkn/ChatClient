"""Choosing a model: the list narrows while typing, in both layouts, for every role."""

import pytest

from chatclient.core.chat import ChatError
from chatclient.providers.base import ProviderError
from chatclient.ui.picker import Picker, PickItem
from test_panel import make_repl, until
from test_panel_flows import flat, running_panel

MODELS = {
    "echo": ["echo", "maker/big-3", "maker/big-3-flash", "maker/big-3:free", "other/tiny:free"],
}
DOWN = "\x1b[B"


@pytest.fixture
def listed(chat, monkeypatch):
    calls = []

    async def list_models(names=None, timeout=8.0):
        calls.append(names)
        return MODELS

    monkeypatch.setattr(chat.registry, "list_models", list_models)
    return calls


def test_every_word_must_match_in_any_order():
    p = Picker("t", [PickItem(m, m) for m in MODELS["echo"]], typed="flash big")
    assert [i.value for i in p.visible()] == ["maker/big-3-flash"]


async def test_panel_list_narrows_while_typing(chat, tmp_path, monkeypatch, listed):
    async with running_panel(chat, tmp_path, monkeypatch) as (view, _repl, send):
        await send("/model")
        await until(lambda: view.picker is not None)
        assert view.picker.selected().value == "echo:echo"  # the current one
        send.raw("big-3")
        await until(lambda: len(view.picker.visible()) == 3)
        send.raw(DOWN)
        await until(lambda: view.picker.index == 1)
        send.raw("\r")
        await until(lambda: not view.is_busy())
        assert view.picker is None and view.input.text == ""
        assert chat.require_session().model == "echo:maker/big-3-flash"
        assert "other/tiny" not in flat(view)  # the list isn't poured into the chat


@pytest.mark.parametrize("key", ["\x1b", "\x03"])
async def test_panel_list_cancelled(chat, tmp_path, monkeypatch, listed, key):
    async with running_panel(chat, tmp_path, monkeypatch) as (view, _repl, send):
        await send("/model")
        await until(lambda: view.picker is not None)
        send.raw("zzz\r")  # nothing matches: Enter leaves the list open
        await until(lambda: view.input.text == "zzz")
        assert view.picker.selected() is None and view.is_busy()
        send.raw(key)
        await until(lambda: not view.is_busy())
        assert view.picker is None and view.input.text == ""
        assert chat.require_session().model == "echo:echo"


async def test_panel_part_of_a_name_opens_the_narrowed_list(chat, tmp_path, monkeypatch, listed):
    async with running_panel(chat, tmp_path, monkeypatch) as (view, _repl, send):
        await send("/model echo tiny")
        await until(lambda: view.picker is not None and view.input.text == "echo tiny")
        assert [i.value for i in view.picker.visible()] == ["echo:other/tiny:free"]
        send.raw("\r")
        await until(lambda: not view.is_busy())
    assert chat.require_session().model == "echo:other/tiny:free"


async def test_typed_names(chat, tmp_path, monkeypatch, listed, capsys):
    repl = make_repl(chat, tmp_path)
    asked = []

    async def pick(title, items, current=None, typed=""):
        asked.append((len(items), typed))

    monkeypatch.setattr(repl, "pick", pick)
    assert await repl.pick_model("t", "echo:not-listed") == "echo:not-listed"
    assert listed == []  # a full name needs no list
    assert await repl.pick_model("t", "maker/big-3:free") == "echo:maker/big-3:free"
    assert await repl.pick_model("t", "maker/big-3") == "echo:maker/big-3"  # not its variants
    assert asked == []
    await repl.pick_model("t", "nonsense")  # no match: said, and the whole list
    assert asked == [(5, "")] and "nonsense" in capsys.readouterr().out
    assert len(listed) == 1  # asked once


async def test_a_failed_provider_is_told_and_asked_again(chat, tmp_path, monkeypatch, capsys):
    repl = make_repl(chat, tmp_path)
    answers = [{**MODELS, "cloud": ProviderError("cloud: timed out")}, {"cloud": ["x"]}]
    reg = chat.registry

    async def list_models(names=None, timeout=8.0):
        return answers.pop(0)

    monkeypatch.setattr(reg, "list_models", list_models)
    monkeypatch.setitem(reg.configs, "cloud", reg.configs["echo"])
    monkeypatch.setattr(reg, "needs_key", lambda name: name == "cloud")
    monkeypatch.setattr(reg.keys, "get", lambda name, pc: "key")
    await repl.load_models()
    assert "timed out" in capsys.readouterr().out and "echo:echo" in repl.known_models
    await repl.load_models()
    assert repl.known_models == ["cloud:x"]
    await repl.load_models()  # complete now: not asked a third time


async def test_no_models_at_all(chat, tmp_path, monkeypatch):
    repl = make_repl(chat, tmp_path)

    async def list_models(names=None, timeout=8.0):
        return {}

    monkeypatch.setattr(chat.registry, "list_models", list_models)
    with pytest.raises(ChatError):
        await repl.pick_model("t")
