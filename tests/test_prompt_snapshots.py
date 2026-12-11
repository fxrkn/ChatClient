"""Everything the app sends to the model, kept word for word in tests/snapshots/.

Any change to what reaches the model breaks one of these, and the diff shows exactly
what changed. Each sentence in them is one of: the fixed rules, the user's own content
(card, persona, notes, messages) or facts (memories, summaries, dates, time passed).

After a deliberate change, rewrite the files and read the diff before committing:
    CHATCLIENT_UPDATE_SNAPSHOTS=1 pytest tests/test_prompt_snapshots.py
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from chatclient.characters import Card
from chatclient.config import Config, MemoryConfig, ProviderConfig
from chatclient.core.chat import DEFAULT_PERSONA_KEY, ChatService, TurnResult
from chatclient.memory.engine import MemoryEngine
from chatclient.providers.base import StreamEvent
from chatclient.providers.echo import EchoProvider
from chatclient.providers.ollama import OllamaProvider
from chatclient.providers.registry import ProviderRegistry
from chatclient.storage import Store
from chatclient.timeutil import to_iso

SNAPSHOTS = Path(__file__).parent / "snapshots"
NOW = datetime(2026, 12, 11, 18, 0, tzinfo=UTC)  # a Friday

MIRA = Card(
    name="Mira",
    description="{{char}} is a 24-year-old lighthouse keeper on a small northern island.",
    personality="Dry humour, patient, curious about strangers.",
    scenario="{{user}} arrives on the island by the evening ferry.",
    first_mes="*Mira lowers her lantern.* The last ferry. You must be {{user}}.",
    mes_example="<START>\n{{user}}: Is it always this windy?\n{{char}}: Only on days ending in y.",
)
ALI = Card(name="Ali", description="A photographer from Izmir.")


@pytest.fixture
def make(tmp_path, monkeypatch):
    """A chat set up like the app's, with fixed time, zone and search (no meaning-based
    recall, so results don't depend on a downloaded model)."""
    for where in ("core.chat", "storage", "memory.engine", "memory.repo"):
        monkeypatch.setattr(f"chatclient.{where}.utcnow", lambda: NOW)
    sent: list[list] = []

    async def record(self, model, messages, params):
        sent.append(list(messages))
        yield StreamEvent(text="ok")

    monkeypatch.setattr(EchoProvider, "stream_chat", record)
    monkeypatch.setattr(OllamaProvider, "stream_chat", record)

    def build(*, character: bool = True, local: bool = False, memory: bool = False):
        config = Config(
            memory=MemoryConfig(embeddings="off", enabled=memory),
            providers={"ollama": ProviderConfig(type="ollama", base_url="http://localhost:11434")},
        )
        store = Store(tmp_path / "s.db", tz=UTC)
        registry = ProviderRegistry(config)
        engine = MemoryEngine(config, store, registry) if memory else None
        chat = ChatService(config, store, registry, engine)
        model = "ollama:m" if local else "echo:echo"
        if character:
            # as in the app: the persona is set once (the default), then a chat starts
            persona = store.add_character("user", Card(**ALI.__dict__))
            store.kv_set(DEFAULT_PERSONA_KEY, str(persona.id))
            char = store.add_character("ai", Card(**MIRA.__dict__))
            chat.new_session(model=model, character_id=char.id)
            assert chat.user_name() == "Ali"
        else:
            chat.new_session(model=model)
        return chat, engine, sent

    yield build


async def say(chat: ChatService, text: str) -> None:
    async for _ in chat.send(text, TurnResult()):
        pass


def check(name: str, messages: list) -> None:
    text = "\n\n".join(f"### {m.role}\n{m.content}" for m in messages) + "\n"
    path = SNAPSHOTS / f"{name}.txt"
    if os.environ.get("CHATCLIENT_UPDATE_SNAPSHOTS"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        return
    assert path.exists(), f"no snapshot yet: run with CHATCLIENT_UPDATE_SNAPSHOTS=1 ({path.name})"
    assert text == path.read_text(encoding="utf-8"), (
        f"what the model receives changed ({path.name}); if intended, update the snapshots "
        "with CHATCLIENT_UPDATE_SNAPSHOTS=1 and read the diff"
    )


async def test_plain_chat(make):
    chat, _, sent = make(character=False)
    await say(chat, "Hello there.")
    check("plain_chat", sent[-1])


async def test_character_on_a_cloud_model(make):
    chat, _, sent = make()
    await say(chat, "What are you reading?")
    check("character_cloud", sent[-1])


async def test_character_on_a_local_model(make):
    chat, _, sent = make(local=True)
    await say(chat, "What are you reading?")
    check("character_local", sent[-1])


async def test_mature_content(make):
    chat, _, sent = make(local=True)
    chat.set_content_mode("mature")
    await say(chat, "Come here.")
    check("character_mature", sent[-1])


async def test_the_cards_own_note(make):
    chat, _, sent = make()
    char = chat.character()
    char.card.post_history_instructions = "{{char}} speaks in short sentences."
    chat.store.update_character(char.id, char.card)
    await say(chat, "Tell me about the island.")
    check("character_card_note", sent[-1])


async def test_the_users_note(make):
    chat, _, sent = make(local=True)
    chat.set_note("Mira takes the lead in this scene.")
    await say(chat, "So, what now?")
    check("user_note", sent[-1])


async def test_a_remembered_memory(make):
    chat, engine, sent = make(local=True, memory=True)
    scope = engine.scope(chat.require_session())
    engine.repo.add_memory(scope, "Ali brought a red kite to the beach.", day="2026-11-01")
    await say(chat, "Do you remember the kite?")
    check("memory_recall", sent[-1])


async def test_a_first_meeting_is_stated_as_a_fact(make):
    chat, _engine, sent = make(local=True, memory=True)
    await say(chat, "Do you remember what we talked about last week?")
    check("first_meeting", sent[-1])


async def test_their_history_and_the_facts_kept(make):
    chat, engine, sent = make(local=True, memory=True)
    s = chat.require_session()
    scope = engine.scope(s)
    for day, text in (("2026-12-08", "Ali told Mira about his job."),
                      ("2026-12-10", "Ali moved to Bristol and baked a lemon cake.")):  # fmt: skip
        chat.store.add_message(s.id, None, "user", "…", day=day, set_head=False)
        engine.repo.add_summary(s.id, "day", text, day=day)
    engine.repo.add_memory(scope, "Ali's cat is called Snow.", kind="fact", key="ali.cat.name",
                           value="Snow", said_by="user", day="2026-12-08")  # fmt: skip
    engine.repo.add_memory(scope, "Mira thinks grey weather suits coffee.", kind="fact",
                           key="mira.opinion.weather", value="suits coffee")  # fmt: skip
    pinned = engine.repo.add_memory(scope, "Ali is allergic to nuts.", day="2026-12-08")
    engine.repo.set_pinned(pinned.id, True)
    engine.repo.add_memory(scope, "Ali laughed at the gulls.", kind="event", day="2026-12-10")
    await say(chat, "Guess who knocked my mug over?")
    check("known_history", sent[-1])


async def test_a_long_break(make):
    chat, _, sent = make(local=True)
    await say(chat, "Good night, Mira.")
    earlier = to_iso(NOW - timedelta(days=3))
    chat.store.conn.execute("UPDATE messages SET created_at = ?", (earlier,))
    await say(chat, "I'm back.")
    check("time_gap", sent[-1])
