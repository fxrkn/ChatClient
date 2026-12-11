"""Mature content setting, private sessions, and declined replies."""

from __future__ import annotations

import pytest
from tests.conftest import ALPHA

from chatclient.config import Config, MemoryConfig, ProviderConfig
from chatclient.core.chat import ChatError, ChatService, TurnResult
from chatclient.memory.engine import MemoryEngine
from chatclient.memory.repo import Scope
from chatclient.providers.base import StreamEvent
from chatclient.providers.echo import EchoProvider
from chatclient.providers.registry import ProviderRegistry


async def say(chat, text):
    r = TurnResult()
    async for _ in chat.send(text, r):
        pass
    return r


# ── content setting ─────────────────────────────────────────────────────────


def test_mature_rules_are_added_only_when_chosen(chat):
    assert chat.content_mode() == "standard"
    assert "Content: mature" not in chat.effective_system_prompt()
    chat.set_content_mode("mature")
    prompt = chat.effective_system_prompt()
    assert "Content: mature" in prompt and "{{" not in prompt
    assert "adults only" in prompt


def test_mature_applies_to_character_chats_too(chat):
    char = chat.store.add_character("ai", ALPHA)
    chat.new_session(model="echo:echo", character_id=char.id)
    chat.set_content_mode("mature")
    prompt = chat.effective_system_prompt()
    assert prompt.startswith("You are Alpha") and "Content: mature" in prompt
    # one line in the rules, before the card: a permission, not a block of directions
    assert prompt.index("Content: mature") < prompt.index("# Alpha")


def test_config_default_and_bad_mode(config, store):
    config.roleplay.content = "mature"
    chat = ChatService(config, store, ProviderRegistry(config))
    chat.new_session(model="echo:echo")
    assert chat.content_mode() == "mature"
    with pytest.raises(ChatError):
        chat.set_content_mode("anything")


# ── private sessions ────────────────────────────────────────────────────────


@pytest.fixture
def mem(store, monkeypatch):
    seen: list[str] = []

    async def model(self, model, messages, params):
        seen.append(messages[-1].content)
        text = '{"memories": []}' if "Return ONLY a JSON object" in messages[-1].content else "ok"
        yield StreamEvent(text=text)

    monkeypatch.setattr(EchoProvider, "stream_chat", model)
    config = Config(
        memory=MemoryConfig(embeddings="off"),
        providers={"local": ProviderConfig(type="openai_compat", base_url="http://localhost:1/v1")},
    )
    registry = ProviderRegistry(config)
    engine = MemoryEngine(config, store, registry)
    chat = ChatService(config, store, registry, engine)
    char = store.add_character("ai", ALPHA)
    chat.new_session(model="echo:echo", character_id=char.id)
    return chat, engine, seen


async def test_private_session_does_no_memory_work(mem):
    chat, engine, seen = mem
    chat.set_private(True)
    await say(chat, "a secret")
    assert engine.repo.next_job() is None  # nothing queued
    assert seen == ["a secret"]  # the reply, and no memory work of any kind
    assert chat.refresh().private


async def test_going_private_forgets_what_memory_took(mem):
    chat, engine, _seen = mem
    s = chat.require_session()
    scope = engine.scope(s)
    engine.repo.add_memory(scope, "Alpha likes rain.", day="2026-01-01")
    engine.repo.add_summary(
        s.id, "segment", "They talked.", start_message_id=None, end_message_id=None
    )
    chat.set_private(True)
    assert engine.repo.list_memories(scope, 10) == []
    assert engine.repo.summaries(s.id, "segment") == []


async def test_private_sessions_are_not_searched_or_indexed(mem):
    chat, engine, _seen = mem
    secret = chat.require_session()
    await say(chat, "lighthouse secret")
    chat.set_private(True)
    other = chat.new_session(model="echo:echo", character_id=secret.character_id)
    scope = Scope(other.id, secret.character_id)
    assert secret.id not in engine.repo.scope_sessions(scope)
    assert all(sid != secret.id for _t, _id, sid, _x in engine.repo.unindexed("m", 100))


# ── declined replies ────────────────────────────────────────────────────────
# Only the provider's own signal counts: no model is asked to judge a reply.


def fake_model(monkeypatch, *, finish=None):
    calls: list[tuple[str, str]] = []

    async def model(self, model, messages, params):
        calls.append((model, messages[-1].content))
        yield StreamEvent(text="I can't continue this.", finish_reason=finish)

    monkeypatch.setattr(EchoProvider, "stream_chat", model)
    return calls


async def test_a_provider_refusal_is_marked_and_skipped_by_memory(chat, monkeypatch):
    fake_model(monkeypatch, finish="CONTENT_FILTER")
    r = await say(chat, "hello")
    assert r.refused and r.message.meta["refused"] is True
    # memory never reads a declined reply as part of the story
    engine = MemoryEngine(chat.config, chat.store, chat.registry)
    lines = engine._lines(chat.require_session(), chat.history())
    assert [text for *_, text in lines] == ["hello"]


async def test_a_soft_refusal_is_just_a_reply(chat, monkeypatch):
    calls = fake_model(monkeypatch, finish="stop")
    r = await say(chat, "hello")
    assert not r.refused and len(calls) == 1  # /regen or /model is the user's call


def test_mature_adds_nothing_next_to_the_message(chat):
    from chatclient.providers.registry import parse_model_ref

    char = chat.store.add_character("ai", ALPHA)
    chat.new_session(model="echo:echo", character_id=char.id)
    chat.set_content_mode("mature")
    assert "Content: mature" in chat.effective_system_prompt()  # stated once, there
    assert "ature" not in chat.reminder(parse_model_ref("echo:echo"))


def test_a_character_keeps_its_own_content_setting(chat):
    from chatclient.characters import Card, set_card_content

    card = Card(name="Kai", description="adult")
    set_card_content(card, "mature")
    kai = chat.store.add_character("ai", card)
    plain = chat.store.add_character("ai", ALPHA)
    chat.new_session(model="echo:echo", character_id=kai.id)
    assert chat.content_mode() == "mature"  # from the card, default is standard
    chat.new_session(model="echo:echo", character_id=plain.id)
    assert chat.content_mode() == "standard"
    assert chat.set_content_mode("mature") == "character"  # /content in a char chat
    assert chat.content_mode() == "mature"
    chat.new_session(model="echo:echo")
    assert chat.content_mode() == "standard"  # the default did not change


def test_who_leads_is_written_into_the_card():
    from chatclient.char_builder import WizardAnswers, build_card

    lead = build_card(WizardAnswers(name="Kai", initiative="lead"), "en")
    assert "Takes the initiative" in lead.personality  # visible and editable, no hidden flag
    follow = build_card(WizardAnswers(name="Kai", initiative="follow"), "tr")
    assert "{{user}}'ın yönlendirmesine bırakır" in follow.personality
    balanced = build_card(WizardAnswers(name="Kai"), "en")
    assert "initiative" not in balanced.personality.lower()
