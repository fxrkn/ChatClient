"""Repetition is measured (by --eval-roleplay); a recycled reply is never rewritten
behind the user's back (/regen is theirs to use)."""

from __future__ import annotations

from tests.conftest import ALPHA

from chatclient.core import freshness
from chatclient.core.chat import TurnResult
from chatclient.providers.base import StreamEvent
from chatclient.providers.echo import EchoProvider

LOOP = (
    "My breath hitches, a sharp intake that feels too loud in the quiet room. I stare at "
    "your lips, the red mark on my paper blurring in my vision."
)


def test_repetition_is_measured():
    assert freshness.repetition(LOOP, [LOOP]) == 1.0
    assert freshness.repetition(LOOP, ["We walk down the empty hall together."]) < 0.1
    line = "My breath catches, a sharp sound far too loud in the quiet room. I look at your lips."
    assert (
        freshness.repetition(line, ["I said something first. " + line])
        >= freshness.REPEAT_THRESHOLD
    )
    assert freshness.repetition("Yes.", ["Yes."]) == 0.0  # too short to judge


async def test_a_recycled_reply_is_kept_as_it_is(chat, monkeypatch, tmp_path):
    from chatclient.i18n import Translator
    from chatclient.paths import resolve_paths
    from chatclient.ui.repl import Repl

    prompts: list[str] = []

    async def model(self, model, messages, params):
        prompts.append(messages[-1].content)
        yield StreamEvent(text=LOOP)

    monkeypatch.setattr(EchoProvider, "stream_chat", model)
    char = chat.store.add_character("ai", ALPHA)
    chat.new_session(model="echo:echo", character_id=char.id)
    paths = resolve_paths(tmp_path)
    paths.ensure()
    repl = Repl(chat, Translator(), paths)
    await repl.reply(lambda r: chat.send("a", r))
    await repl.reply(lambda r: chat.send("b", r))
    assert len(prompts) == 2 and chat.last_reply().content == LOOP
    assert all("My breath hitches" not in p for p in prompts)  # never quoted back


async def test_turn_result_has_no_repetition_any_more():
    assert not hasattr(TurnResult(), "repetition")


def test_example_lines_are_capped():
    from chatclient.char_builder import clean_field

    many = "\n".join(f"<START>\n{{{{user}}}}: q{i}\n{{{{char}}}}: a{i}" for i in range(9))
    out = clean_field("mes_example", many)
    assert out.count("<START>") == 2 and "q1" in out and "q2" not in out
