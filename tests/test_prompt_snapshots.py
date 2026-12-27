"""Everything the app sends to the model, kept word for word in tests/snapshots/.

Any change to what reaches the model breaks one of these, and the diff shows exactly
what changed. Each sentence in them is one of: the fixed rules, the user's own content
(card, persona, notes, messages) or facts (memories, summaries).

After a deliberate change, rewrite the files and read the diff before committing:
    CHATCLIENT_UPDATE_SNAPSHOTS=1 pytest tests/test_prompt_snapshots.py
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from chatclient.characters import Card
from chatclient.config import Config, MemoryConfig, ModelsConfig, ProviderConfig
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
    for where in ("core.chat", "storage", "memory.engine", "memory.repo", "memory.notes"):
        monkeypatch.setattr(f"chatclient.{where}.utcnow", lambda: NOW)
    sent: list[list] = []

    async def record(self, model, messages, params):
        if model == "pick":  # the selector: the first note, please
            yield StreamEvent(text='{"notes": [1]}')
            return
        sent.append(list(messages))
        yield StreamEvent(text="ok")

    monkeypatch.setattr(EchoProvider, "stream_chat", record)
    monkeypatch.setattr(OllamaProvider, "stream_chat", record)

    def build(*, character: bool = True, local: bool = False, memory: bool = False):
        config = Config(
            models=ModelsConfig(selector="echo:pick"),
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
    engine.notes.add(scope, "Ali brought a red kite to the beach.", day="2026-11-01")
    await say(chat, "Do you remember the kite?")
    check("memory_recall", sent[-1])


async def test_their_history_and_the_pinned_notes(make):
    chat, engine, sent = make(local=True, memory=True)
    scope = engine.scope(chat.require_session())
    engine.notes.add(scope, "Ali's cat is called Snow.", day="2026-12-08")
    engine.notes.add(scope, "Ali is allergic to nuts.", day="2026-12-08", pinned=True)
    await say(chat, "Guess who knocked my mug over?")
    check("known_history", sent[-1])


async def test_what_the_selector_is_asked(make):
    from chatclient.memory import selector

    notes = ["Ali's cat is called Snow.", "Ali is allergic to nuts."]
    earlier = [("Ali", "My mug!"), ("Mira", "*looks up* What happened?")]
    check("selector", selector.prompt("Mira", "Ali", notes, earlier, "Guess who did it?", [1]))


async def test_what_the_extractor_is_asked(make):
    from chatclient.memory import extractor

    new = [("", "Ali", "I moved to Bristol yesterday."), ("", "Mira", "Oh!")]
    earlier = [("Ali", "Big news.")]
    check("extractor", extractor.prompt("Mira", "Ali", ["Ali lives in Leeds."], earlier, new))
    # without a character there is no story time: the calendar counts
    dated = [("2026-12-10", who, text) for _, who, text in new]
    kept = ["(2026-12-08) User lives in Leeds."]
    check("extractor_plain", extractor.prompt("Assistant", "User", kept, earlier, dated))


async def test_the_real_clock_stays_out_of_a_story(make):
    """Three days away from the app: the same request as three seconds away."""
    chat, engine, sent = make(local=True, memory=True)
    engine.notes.add(engine.scope(chat.require_session()), "Ali likes tea.", day="2026-11-01")
    await say(chat, "Good night, Mira.")
    earlier = to_iso(NOW - timedelta(days=3))
    chat.store.conn.execute(
        "UPDATE messages SET created_at = ?, local_day = '2026-12-08'", (earlier,)
    )
    await say(chat, "I'm back.")
    everything = "\n".join(m.content for m in sent[-1])
    assert sent[-1][-1].content == "I'm back." and "- Ali likes tea." in everything
    assert "ago" not in everything and "2026" not in everything


async def test_a_plain_chat_knows_the_days(make):
    chat, engine, sent = make(character=False, memory=True)
    engine.notes.add(engine.scope(chat.require_session()), "The exam is hard.", day="2026-12-08")
    await say(chat, "Hello.")
    system = sent[-1][0].content
    assert "- (2026-12-08) The exam is hard." in system and "Current date: 2026-12-11" in system
