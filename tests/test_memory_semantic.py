"""Semantic candidates, raw-message quotes, facts replaced by key, no insights."""

import json
import re

import pytest

from chatclient.characters import Card
from chatclient.config import Config, MemoryConfig, ProviderConfig
from chatclient.core.chat import ChatService, TurnResult
from chatclient.memory.embed import VectorIndex, to_blob
from chatclient.memory.engine import MemoryEngine
from chatclient.memory.repo import same_value
from chatclient.providers.base import StreamEvent
from chatclient.providers.echo import EchoProvider
from chatclient.providers.registry import ProviderRegistry
from chatclient.text import normalize_for_search

# A tiny stand-in for a real embedding model: words map to "concepts", so texts with
# the same meaning but no shared words end up close (like the real model does).
CONCEPTS = {
    "sad": ("sad", "awful", "sorrow", "cried", "rough"),
    "pet": ("cat", "kitten", "animal", "snow"),
    "night": ("evening", "night"),
    "map": ("chart", "treasure"),
    "work": ("software", "job", "profession", "works"),
}


class FakeEmbedder:
    name = "fake:concepts"
    loaded = True

    async def embed(self, texts):
        out = []
        for text in texts:
            norm = normalize_for_search(text)
            vec = [float(sum(norm.count(w) for w in words)) for words in CONCEPTS.values()]
            out.append([*vec, 0.01])  # never all-zero
        return out


def scripted_model(script, calls):
    """Memory passes pop JSON from ``script``; chat replies say ok."""

    async def stream(self, model, messages, params):
        prompt = messages[-1].content
        calls.append("\n".join(m.content for m in messages))
        if "Return ONLY a JSON object" in prompt:
            text = json.dumps(script.pop(0) if script else {"memories": []}, ensure_ascii=False)
        else:
            text = "Okay."
        yield StreamEvent(text=text)

    return stream


@pytest.fixture
def setup(store, monkeypatch):
    script: list[dict] = []
    calls: list[str] = []
    monkeypatch.setattr(EchoProvider, "stream_chat", scripted_model(script, calls))
    config = Config(
        memory=MemoryConfig(every_exchanges=1, keep_recent_messages=2),
        providers={"local": ProviderConfig(type="openai_compat", base_url="http://localhost:1/v1")},
    )
    registry = ProviderRegistry(config)
    engine = MemoryEngine(config, store, registry)
    engine.embedder = FakeEmbedder()
    engine.semantic = "waiting"
    chat = ChatService(config, store, registry, engine)
    char = store.add_character("ai", Card(name="Ada"))
    chat.new_session(model="echo:echo", character_id=char.id)
    chat.set_persona(Card(name="Ali"))
    return chat, engine, script, calls


async def say(chat, text):
    r = TurnResult()
    async for _ in chat.send(text, r):
        pass
    return r


def test_same_value():
    assert same_value("Snow", "snow.")
    assert same_value("London", "in London")
    assert not same_value("Snow", "Button")
    assert same_value(None, "x")  # unknown is never a contradiction


def test_vector_index_filters_by_type_session_and_owner():
    idx = VectorIndex()
    idx.load("m", [("memory", 1, 10, to_blob([1, 0])), ("message", 2, 10, to_blob([1, 0.1])),
                   ("message", 3, 20, to_blob([0, 1]))])  # fmt: skip
    assert idx.search([1, 0], owner_type="message")[0][0] == 2
    assert [i for i, _ in idx.search([1, 0], owner_type="message", sessions={20})] == [3]
    assert idx.search([1, 0], owner_type="memory", owners={99}) == []
    assert idx.search([1, 0, 0], owner_type="memory") == []  # wrong dimension: ignored


# ── stage 0: indexing ────────────────────────────────────────────────────────


async def test_index_runs_first_and_vectors_everything(setup):
    chat, engine, script, _ = setup
    script.append({"memories": [{"content": "Ali was very sad that evening."}]})
    await say(chat, "I felt awful today.")
    job = engine.repo.next_job()
    assert job.kind == "index"  # cheapest first, though queued alongside the memory pass
    engine.repo.release_job(job.id)
    await engine.run_all()
    assert engine.semantic == "ready"
    assert engine.repo.count_unindexed(engine.embedder.name) == 0  # incl. the new memory


# ── candidates that don't depend on shared words or on the extractor ─────────


async def test_meaning_based_candidates_without_shared_words(setup):
    chat, engine, _script, calls = setup
    scope = engine.scope(chat.require_session())
    engine.repo.add_memory(scope, "Ali was very sad that evening because he missed his father.")
    engine.repo.add_memory(scope, "Ali works as a software developer in London.")
    engine.repo.enqueue(None, "index")
    await engine.run_all()
    await say(chat, "Remember my rough night?")  # no word in common with the memory
    assert "Ali was very sad that evening" in calls[-1]
    assert "software developer" not in calls[-1]  # below the similarity floor


async def test_raw_messages_are_quoted_when_nothing_was_extracted(setup):
    chat, engine, _script, calls = setup
    await say(chat, "By the way, my sister is called Emma, she lives in Leeds.")
    for i in range(6):
        await say(chat, f"another topic {i}")
    await engine.run_all()  # the scripted extractor returns nothing for all of these
    assert engine.repo.count_memories(engine.scope(chat.require_session())) == 0
    chat.set_param("context_tokens", "900")  # so the early message is off screen
    await say(chat, "What did Emma say last week?")
    assert 'Ali: "By the way, my sister is called Emma, she lives in Leeds."' in calls[-1]


async def test_quotes_skip_messages_still_on_screen(setup):
    chat, engine, _script, calls = setup
    await say(chat, "Emma called today.")
    await engine.run_all()
    await say(chat, "What did Emma say?")
    assert "Said in earlier conversations" not in calls[-1]  # it's right there in the history


# ── contradictions: the model names the fact, the code compares ──────────────

CAT_SNOW = {"memories": [{"content": "Ali's cat is called Snow.", "said_by": "Ali",
            "fact": {"key": "Ali.cat.name", "value": "Snow"}}]}  # fmt: skip
CAT_BUTTON = {"memories": [{"content": "Ali's cat is called Button.", "said_by": "Ali",
              "fact": {"key": "ali.cat.name", "value": "Button"}}]}  # fmt: skip


async def test_a_newer_fact_replaces_the_older_one(setup):
    chat, engine, script, calls = setup
    script += [CAT_SNOW, CAT_BUTTON]
    await say(chat, "My cat is called Snow.")
    await engine.run_all()
    await say(chat, "Button was very naughty today.")
    pass_prompt = None
    await engine.run_all()
    pass_prompt = next(c for c in reversed(calls) if "Known fact keys" in c)
    assert "- ali cat name = Snow" in pass_prompt  # existing keys are offered for reuse
    scope = engine.scope(chat.require_session())
    mems = {m.value: m for m in engine.repo.list_memories(scope)}
    assert mems["Snow"].outdated and not mems["Button"].outdated  # newest wins, old kept
    assert not any("Do they contradict each other" in c for c in calls)  # no model call
    await say(chat, "Anyway, what shall we do today?")
    assert "said earlier" not in calls[-1]  # recorded, not pushed into the turn


async def test_two_tellings_of_a_moment_are_not_a_contradiction(setup):
    """Seen in a real chat: the same moment described twice, under one fact key, made
    the character say "but you told me…" for nothing."""
    chat, engine, script, _calls = setup
    first = {
        "memories": [
            {
                "content": "Lena found the coffee bitter.",
                "kind": "fact",
                "fact": {"key": "lena.coffee.taste", "value": "bitter"},
            }
        ]
    }
    again = {"memories": [{"content": "Lena, for the first time, found the coffee bitter but fine.",
                           "kind": "fact", "fact": {"key": "lena.coffee.taste",
                                                    "value": "bitter but fine"}}]}  # fmt: skip
    as_event = {"memories": [{"content": "Lena tasted the coffee.", "kind": "event",
                              "fact": {"key": "lena.coffee.taste", "value": "tasted"}}]}  # fmt: skip
    script += [first, again, as_event]
    for text in ("a", "b", "c"):
        await say(chat, text)
        await engine.run_all()
    scope = engine.scope(chat.require_session())
    assert not any(m.outdated for m in engine.repo.list_memories(scope))  # nothing replaced


async def test_the_characters_word_never_replaces_the_users(setup):
    chat, engine, script, calls = setup
    char_says = {"memories": [{"content": "Ada said the cat is called Tabby.",
                 "said_by": "Ada", "fact": {"key": "Ali.cat.name", "value": "Tabby"}}]}  # fmt: skip
    script += [CAT_SNOW, char_says]
    await say(chat, "My cat is called Snow.")
    await engine.run_all()
    await say(chat, "How do you like my cat?")
    await engine.run_all()
    scope = engine.scope(chat.require_session())
    mems = {m.value: m for m in engine.repo.list_memories(scope)}
    assert not mems["Snow"].outdated and mems["Tabby"].outdated  # Ali's own word stays
    await say(chat, "What is my cat called?")
    assert "Tabby" not in calls[-1] and "later said" not in calls[-1]


async def test_same_value_is_a_duplicate_not_a_conflict(setup):
    chat, engine, script, _ = setup
    script += [CAT_SNOW, CAT_SNOW]
    await say(chat, "My cat is called Snow.")
    await engine.run_all()
    await say(chat, "Snow is asleep.")
    await engine.run_all()
    assert engine.repo.count_memories(engine.scope(chat.require_session())) == 1


# ── memory draws no conclusions of its own ───────────────────────────────────


async def test_no_insights_are_made_and_old_ones_are_not_recalled(setup):
    chat, engine, _script, calls = setup
    scope = engine.scope(chat.require_session())
    for i in range(12):
        engine.repo.add_memory(scope, f"A separate fact about Ali, number {i}.")
    await say(chat, "hi")
    await engine.run_all()
    assert not any(m.kind == "insight" for m in engine.repo.list_memories(scope, 50))
    assert not any("learned about" in c for c in calls)  # no model was asked for one

    # one made by an older version: a guess about the user, kept but not sent
    old = engine.repo.add_memory(scope, "Ali is very attached to his cat.", kind="insight")

    def sent() -> str:
        return "\n".join(m.content for m in chat.last_prompt())

    await say(chat, "is Ali attached to his cat")
    assert "very attached to his cat" not in sent()
    engine.repo.set_pinned(old.id, True)  # pinned by the user: their choice
    await say(chat, "is Ali attached to his cat")
    assert "very attached to his cat" in chat.last_prompt()[0].content  # always in mind


# ── /memory status shows the semantic state ──────────────────────────────────


async def test_status_and_an_outdated_fact_in_the_list(setup, tmp_path, capsys):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from chatclient.i18n import Translator
    from chatclient.paths import resolve_paths
    from chatclient.ui.repl import Repl

    chat, engine, script, _ = setup
    script += [CAT_SNOW, CAT_BUTTON]
    await say(chat, "My cat is called Snow.")
    await engine.run_all()
    await say(chat, "Button is asleep.")
    await engine.run_all()
    paths = resolve_paths(tmp_path)
    paths.ensure()
    repl = Repl(chat, Translator(), paths)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text("/memory status\r/memory\r/quit\r")
        await repl.run([])
    out = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
    assert "Meaning-based recall: ready fake:concepts" in out
    assert "Ali's cat is called Snow." in out and "Button" in out
    assert "outdated" in out


def test_only_the_users_own_words_are_quoted_back(tmp_path):
    """The character's old prose quoted back gets copied by small models (a loop)."""
    from chatclient.characters import Card
    from chatclient.config import Config, MemoryConfig
    from chatclient.memory.engine import Candidates, MemoryEngine
    from chatclient.providers.registry import ProviderRegistry
    from chatclient.storage import Store

    store = Store(tmp_path / "q.db")
    config = Config(memory=MemoryConfig(embeddings="off"))
    engine = MemoryEngine(config, store, ProviderRegistry(config))
    char = store.add_character("ai", Card(name="Vera"))
    s = store.create_session("echo:echo")
    store.update_session(s.id, character_id=char.id)
    u = store.add_message(s.id, None, "user", "My exam is on Friday.")
    a = store.add_message(s.id, u.id, "assistant", "My mind is a storm crashing on the shore.")
    s = store.get_session(s.id)
    rec = engine._select(s, Candidates([], [u, a], []))
    assert [q.id for q in rec.quotes] == [u.id]
    store.close()


def test_memory_pass_asks_for_facts_not_style():
    from chatclient.memory.tasks import memory_pass_prompt

    prompt = memory_pass_prompt("Mira", "Sam", [], [("2026-11-13", "Mira", "x")])[-1].content
    assert "Never record how something was described" in prompt
    assert "probably made up" in prompt
