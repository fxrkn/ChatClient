"""One turn, as the model receives it: a stable system prompt,
the history verbatim, and only facts next to the user's untouched message."""

import pytest

from chatclient.characters import Card
from chatclient.config import Config, MemoryConfig, ModelsConfig, ProviderConfig
from chatclient.core.chat import ChatService, TurnResult
from chatclient.memory.engine import MemoryEngine
from chatclient.providers.base import StreamEvent
from chatclient.providers.echo import EchoProvider
from chatclient.providers.registry import ProviderRegistry

BACKGROUND = "[Background, not part of Ali's message:"


@pytest.fixture
def env(store, monkeypatch):
    calls: list[list] = []

    async def model(self, model, messages, params):
        calls.append(list(messages))
        if model == "pick":  # the selector always wants the first note
            yield StreamEvent(text='{"notes": [1]}')
        else:
            yield StreamEvent(text="ok")

    monkeypatch.setattr(EchoProvider, "stream_chat", model)
    config = Config(
        models=ModelsConfig(selector="echo:pick"),
        memory=MemoryConfig(embeddings="off"),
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


async def test_one_small_call_before_the_reply_when_notes_dont_fit(env, monkeypatch):
    chat, engine, calls = env
    await say(chat, "Hello.")
    assert len(calls) == 1  # no notes: nothing to pick from
    engine.notes.add(engine.scope(chat.require_session()), "Ali brought a red kite.")
    await say(chat, "Do you remember the kite?")
    assert len(calls) == 2  # it goes along anyway: nothing to pick
    monkeypatch.setattr("chatclient.memory.engine.NOTES_SHARE", 0)  # no note fits
    await say(chat, "Do you remember the kite?")
    assert len(calls) == 4


async def test_the_users_message_reaches_the_model_untouched(env, monkeypatch):
    monkeypatch.setattr("chatclient.memory.engine.NOTES_SHARE", 0)  # no note fits
    chat, engine, calls = env
    scope = engine.scope(chat.require_session())
    engine.notes.add(scope, "Ali brought a red kite to the beach.", day="2026-11-01")
    await say(chat, "Do you remember the kite?")
    last = calls[-1][-1]
    assert last.role == "user" and last.content.endswith("\n\nDo you remember the kite?")
    assert last.content.startswith(BACKGROUND)
    assert "Mira remembers:" in last.content and "red kite" in last.content
    assert chat.last_user_message().content == "Do you remember the kite?"  # stored clean


async def test_the_background_rides_only_on_the_newest_message(env, monkeypatch):
    monkeypatch.setattr("chatclient.memory.engine.NOTES_SHARE", 0)  # no note fits
    chat, engine, calls = env
    engine.notes.add(engine.scope(chat.require_session()), "Ali brought a red kite.")
    await say(chat, "Do you remember the kite?")
    await say(chat, "And the kite again?")
    sent = calls[-1]
    assert sum("[Background" in m.content for m in sent) == 1
    assert sent[-1].content.startswith(BACKGROUND)


async def test_no_instructions_in_the_background_on_a_cloud_model(env):
    chat, _engine, calls = env
    await say(chat, "hello")  # nothing recalled, a remote model: nothing added at all
    assert calls[-1][-1].content == "hello"


def test_nothing_is_added_next_to_the_message_without_a_card_note(env):
    chat, _engine, _calls = env
    assert chat.card_note() == ""  # no line of the app's own, on any model


def test_the_cards_own_note_is_used_on_every_model(env):
    chat, _engine, _calls = env
    char = chat.character()
    char.card.post_history_instructions = "{{char}} speaks in short sentences."
    chat.store.update_character(char.id, char.card)
    assert chat.card_note() == "Mira speaks in short sentences."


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
    # behind the message, read last: the user's wish, not a fact in the background
    assert last == "hello\n\n[Ali's note, outside the story: Ali leads the story for now]"
    assert "Ali leads" not in calls[-1][0].content  # next to the message, not in the system
    await say(chat, "and now?")
    assert "Ali's note" in calls[-1][-1].content  # every message, not once
    assert "Ali's note" not in calls[-1][-3].content  # earlier messages stay as they were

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
    assert "'s note" not in calls[-1][-1].content


async def test_a_private_chat_gets_no_memory(env):
    chat, engine, calls = env
    engine.notes.add(engine.scope(chat.require_session()), "Ali brought a red kite.")
    chat.set_private(True)
    await say(chat, "Do you remember the kite?")
    assert "red kite" not in calls[-1][-1].content


def test_word_start_matching_is_generic():
    from chatclient.memory.repo import shares_a_word_start

    assert shares_a_word_start("where did we find the charts", "A chart was found.")
    assert shares_a_word_start("my cat's painting", "Ali painted his cat.")
    assert shares_a_word_start("the lighthouses", "We climbed the lighthouse.")
    assert not shares_a_word_start("running", "She was singing.")  # ending only
