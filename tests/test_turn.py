"""One turn, as the model receives it: a stable system prompt,
the history verbatim, and only facts next to the user's untouched message. No model
is asked anything before the reply."""

from datetime import timedelta

import pytest

from chatclient.characters import DEFAULT_REMINDER, Card
from chatclient.config import Config, MemoryConfig, ProviderConfig
from chatclient.core.chat import ChatService, TurnResult
from chatclient.memory.engine import MemoryEngine
from chatclient.providers.base import StreamEvent
from chatclient.providers.echo import EchoProvider
from chatclient.providers.registry import ProviderRegistry, parse_model_ref
from chatclient.timeutil import to_iso, utcnow

BACKGROUND = "[Background, not part of Ali's message:"


@pytest.fixture
def env(store, monkeypatch):
    calls: list[list] = []

    async def model(self, model, messages, params):
        calls.append(list(messages))
        if "Return ONLY a JSON object" in messages[-1].content:
            yield StreamEvent(text='{"memories": []}')
        else:
            yield StreamEvent(text="ok")

    monkeypatch.setattr(EchoProvider, "stream_chat", model)
    config = Config(
        memory=MemoryConfig(),
        providers={
            "ollama": ProviderConfig(type="ollama", base_url="http://localhost:11434"),
            "lan": ProviderConfig(type="openai_compat", base_url="http://127.0.0.1:5000/v1"),
            "cloud": ProviderConfig(type="openai_compat", base_url="https://api.example.com/v1"),
        },
    )
    registry = ProviderRegistry(config)
    engine = MemoryEngine(config, store, registry)
    chat = ChatService(config, store, registry, engine)
    char = store.add_character("ai", Card(name="Mira", description="{{char}} keeps a lighthouse."))
    chat.new_session(model="echo:echo", character_id=char.id)
    chat.set_persona(Card(name="Ali"))
    return chat, engine, calls


async def say(chat, text):
    r = TurnResult()
    async for _ in chat.send(text, r):
        pass
    return r


async def test_one_model_call_per_turn(env):
    chat, engine, calls = env
    engine.scope(chat.require_session())
    engine.repo.add_memory(engine.scope(chat.require_session()), "Ali brought a red kite.")
    await say(chat, "Do you remember the kite?")
    assert len(calls) == 1  # the reply; memory work waits for the background


async def test_the_users_message_reaches_the_model_untouched(env):
    chat, engine, calls = env
    scope = engine.scope(chat.require_session())
    engine.repo.add_memory(scope, "Ali brought a red kite to the beach.", day="2026-11-01")
    await say(chat, "Do you remember the kite?")
    last = calls[-1][-1]
    assert last.role == "user" and last.content.endswith("\n\nDo you remember the kite?")
    assert last.content.startswith(BACKGROUND)
    assert "Mira remembers:" in last.content and "red kite" in last.content
    assert chat.last_user_message().content == "Do you remember the kite?"  # stored clean


async def test_the_background_rides_only_on_the_newest_message(env):
    chat, engine, calls = env
    engine.repo.add_memory(engine.scope(chat.require_session()), "Ali brought a red kite.")
    await say(chat, "Do you remember the kite?")
    await say(chat, "And the kite again?")
    sent = calls[-1]
    assert sum("[Background" in m.content for m in sent) == 1
    assert sent[-1].content.startswith(BACKGROUND)


async def test_no_instructions_in_the_background_on_a_cloud_model(env):
    chat, _engine, calls = env
    await say(chat, "hello")  # nothing recalled, a remote model: nothing added at all
    assert calls[-1][-1].content == "hello"


def test_the_reminder_is_on_for_local_models_only(env):
    chat, _engine, _calls = env
    for spec, local in (("ollama:x", True), ("lan:x", True), ("cloud:x", False), ("echo:echo", False)):  # fmt: skip
        ref = parse_model_ref(spec)
        assert chat.is_local(ref) is local
        assert (chat.reminder(ref) != "") is local
    assert (
        chat.reminder(parse_model_ref("ollama:x"))
        == "Reply as Mira only; Ali writes their own part."
    )
    chat.config.roleplay.reminder = "on"
    assert chat.reminder(parse_model_ref("cloud:x"))
    chat.config.roleplay.reminder = "off"
    assert chat.reminder(parse_model_ref("ollama:x")) == ""
    assert DEFAULT_REMINDER.startswith("Reply as {{char}}")


def test_the_cards_own_note_is_used_on_every_model(env):
    chat, _engine, _calls = env
    char = chat.character()
    char.card.post_history_instructions = "{{char}} speaks in short sentences."
    chat.store.update_character(char.id, char.card)
    assert chat.reminder(parse_model_ref("cloud:x")) == "Mira speaks in short sentences."


async def test_a_long_break_is_told_as_a_fact(env):
    chat, _engine, calls = env
    await say(chat, "good night")
    first = chat.last_user_message()
    old = to_iso(utcnow() - timedelta(days=3))
    chat.store.conn.execute("UPDATE messages SET created_at=? WHERE id=?", (old, first.id))
    reply = chat.last_reply()
    chat.store.conn.execute("UPDATE messages SET created_at=? WHERE id=?", (old, reply.id))
    await say(chat, "morning!")
    last = calls[-1][-1].content
    assert "3 days ago" in last and last.endswith("morning!")


def test_the_system_prompt_is_calm_and_has_no_hidden_notes(env):
    chat, _engine, _calls = env
    system = chat.effective_system_prompt()
    assert "Stay in character" in system and "Mira keeps a lighthouse." in system
    for loud in ("MUST", "NEVER", "Story note", "Fact check", "direction"):
        assert loud not in system


async def test_prompt_shows_what_was_sent_in_this_chat_only(env):
    chat, _engine, calls = env
    assert chat.last_prompt() == []
    await say(chat, "hello")
    assert chat.last_prompt() == calls[-1]
    first = chat.require_session().id
    chat.new_session(model="echo:echo")
    assert chat.last_prompt() == []  # never shown in another chat
    chat.open_session(first)
    assert chat.last_prompt() == calls[-1]


async def test_the_users_note_goes_with_every_message_until_cleared(env):
    from chatclient.core.chat import ChatError

    chat, _engine, calls = env
    assert chat.note() == ""
    assert chat.set_note("  Ali leads   the story for now ") == "Ali leads the story for now"
    await say(chat, "hello")
    last = calls[-1][-1].content
    assert last.startswith(BACKGROUND) and last.endswith("\n\nhello")  # the message untouched
    assert "Ali's note: Ali leads the story for now" in last
    assert "Ali leads" not in calls[-1][0].content  # next to the message, not in the system
    await say(chat, "and now?")
    assert "Ali's note:" in calls[-1][-1].content  # every message, not once
    assert "Ali's note:" not in calls[-1][-3].content  # earlier messages stay as they were

    first = chat.require_session().id
    chat.new_session(model="echo:echo", character_id=chat.character().id)
    assert chat.note() == ""  # a note belongs to one chat
    chat.open_session(first)
    assert chat.note() == "Ali leads the story for now"  # kept with the session
    assert chat.gen_params().temperature == chat.config.generation.temperature  # not a param

    with pytest.raises(ChatError):
        chat.set_note("x" * 301)
    assert chat.set_note(None) == ""
    await say(chat, "hi")
    assert "note:" not in calls[-1][-1].content


async def test_a_private_chat_gets_no_memory(env):
    chat, engine, calls = env
    engine.repo.add_memory(engine.scope(chat.require_session()), "Ali brought a red kite.")
    chat.set_private(True)
    await say(chat, "Do you remember the kite?")
    assert "red kite" not in calls[-1][-1].content


def test_word_start_matching_is_generic():
    from chatclient.memory.repo import shares_a_word_start

    assert shares_a_word_start("haritayı nerede bulduk", "Bir harita bulundu.")
    assert shares_a_word_start("kedimin adı", "Ali'nin kedisinin adı Pamuk.")
    assert shares_a_word_start("the lighthouses", "We climbed the lighthouse.")
    assert not shares_a_word_start("hatırlıyor musun", "İstanbul'da çalışıyor.")  # ending only
