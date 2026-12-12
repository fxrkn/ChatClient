"""Long-term memory: parsing model output, storage, jobs, summaries, the prompt."""

import json
import re
from datetime import timedelta

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from chatclient.characters import Card
from chatclient.config import Config, MemoryConfig, ProviderConfig
from chatclient.core.chat import ChatService, TurnResult
from chatclient.i18n import Translator
from chatclient.memory.engine import MemoryEngine
from chatclient.memory.repo import MemoryRepo, Scope, normalize_key, similarity, trigram_query
from chatclient.memory.tasks import parse_dates, parse_json, parse_pass
from chatclient.paths import resolve_paths
from chatclient.providers.base import StreamEvent
from chatclient.providers.echo import EchoProvider
from chatclient.providers.registry import ProviderRegistry
from chatclient.ui.repl import Repl

ANSI = re.compile(r"\x1b\[[0-9;]*m")


# ── forgiving parsing of model output ────────────────────────────────────────


def test_parse_pass_tolerates_fences_trailing_commas_and_loose_values():
    raw = """Sure! Here you go:
```json
{"memories": [
   {"content": "Ali is a fisherman by the coast.", "kind": "fact", "importance": "high", "people": "Ali, Ayla",},
   {"content": "Ali's cat is called Pamuk.", "importance": 4, "fact": {"key": "Ali.cat.name", "value": "Pamuk"}},
   "Ali takes his coffee without sugar.",
   {"content": "   "},
 ],
 "scene": {"location": "Harbour", "mood": "calm"},
}
```"""
    res = parse_pass(raw)
    assert [m.content for m in res.memories] == [
        "Ali is a fisherman by the coast.", "Ali's cat is called Pamuk.", "Ali takes his coffee without sugar.",
    ]  # fmt: skip
    assert res.memories[0].importance == 0.8 and res.memories[0].people == ["Ali", "Ayla"]
    assert (res.memories[1].key, res.memories[1].value) == ("Ali.cat.name", "Pamuk")
    assert not hasattr(res, "scene")  # a scene sent anyway is ignored
    assert parse_json("no json here") is None
    assert parse_pass("[1, 2]") is None


def test_memory_notes_cut_off_by_the_token_limit_keep_their_whole_items():
    raw = (
        '{"memories": [{"content": "Ali moved to Bristol.", "kind": "fact", "said_by": "Ali"}, '
        '{"content": "Ali has a cat {called} \\"Snow\\".", "kind": "fact"}, '
        '{"content": "Ali likes long wal'
    )
    res = parse_pass(raw)
    assert [m.content for m in res.memories] == [
        "Ali moved to Bristol.", 'Ali has a cat {called} "Snow".',
    ]  # fmt: skip
    assert parse_pass('{"memories": [{"content": "cut') is None  # nothing whole: unreadable


def test_parse_dates_is_forgiving():
    raw = ["2026-11-12", {"from": "2026-11-09", "to": "bad"}, {"from": "2026-11-05", "to": "2026-11-01"}]  # fmt: skip
    assert parse_dates(raw) == [("2026-11-12", "2026-11-12"), ("2026-11-01", "2026-11-05")]
    assert parse_dates(None) == [] and parse_dates("nonsense") == []


def test_text_helpers():
    assert similarity("Ali is a fisherman, in Café Zoë", "ali is a fisherman in cafe zoe") == 1.0
    assert similarity("Ali fisherman", "Ayla teacher") == 0.0
    assert normalize_key("Ali.Cat_Name ") == "ali cat name"
    assert normalize_key("  ") is None
    q = trigram_query("Lighthouses")
    assert '"lig"' in q and '"use"' in q and " OR " in q


# ── storage ──────────────────────────────────────────────────────────────────


def test_fuzzy_search_finds_suffixed_words_without_rules(store):
    s = store.create_session(None)
    repo = MemoryRepo(store)
    scope = Scope(s.id)
    chart = repo.add_memory(scope, "A sealed chart was found in the lighthouse.",
                            place="Lighthouse", people=["Ayla"], day="2026-11-12")  # fmt: skip
    repo.add_memory(scope, "Ali drinks his tea without sugar.", kind="preference")
    assert repo.keyword_search(scope, "where did we find those charts?")[0] == chart.id
    assert repo.keyword_search(scope, "lighthouses")[0] == chart.id
    ents = {name: eid for eid, name, _n, _k in repo.entities(scope)}
    assert set(ents) == {"Lighthouse", "Ayla"}
    assert repo.memories_for_entities([ents["Ayla"]]) == [chart.id]
    assert repo.memories_on_days(scope, ["2026-11-12"]) == [chart.id]
    assert repo.find_duplicate(scope, "A sealed chart was found in the lighthouse") is not None
    assert repo.set_pinned(chart.id, True) and repo.pinned_ids(scope) == [chart.id]
    assert repo.delete_memory(chart.id) and chart.id not in repo.keyword_search(scope, "chart")


def test_character_scope_spans_sessions(store):
    char = store.add_character("ai", Card(name="Ada"))
    s1, s2 = store.create_session(None), store.create_session(None)
    repo = MemoryRepo(store)
    repo.add_memory(Scope(s1.id, char.id), "The user's cat is called Pamuk.")
    assert repo.keyword_search(Scope(s2.id, char.id), "what was my cat called") != []
    assert repo.keyword_search(Scope(s2.id), "what was my cat called") == []  # session scope: no


def test_deleting_session_or_character_cleans_memory_index(store):
    char = store.add_character("ai", Card(name="Ada"))
    s = store.create_session(None)
    repo = MemoryRepo(store)
    repo.add_memory(Scope(s.id), "a session memory to delete")
    repo.add_memory(Scope(s.id, char.id), "a character memory to delete")
    store.delete_character(char.id)
    store.delete_session(s.id)
    assert store.conn.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0] == 0
    assert store.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0


def test_job_queue(store):
    s = store.create_session(None)
    repo = MemoryRepo(store)
    assert repo.enqueue(s.id, "memory_pass") and not repo.enqueue(s.id, "memory_pass")  # deduped
    assert repo.enqueue(s.id, "day", {"day": "2026-11-12"})
    assert repo.enqueue(None, "index")
    assert repo.next_job().kind == "index"  # cheapest first
    job = repo.next_job()
    assert job.kind == "memory_pass"
    repo.release_job(job.id)
    assert repo.next_job().id == job.id  # back in the queue
    repo.fail_job(job.id, "boom", retry_after="9999-01-01T00:00:00+00:00", give_up=False)
    assert repo.next_job().kind == "day"  # the failed one waits for its retry time
    repo.reset_stale_jobs()
    assert repo.job_stats()["pending"] == 3


# ── the engine end to end (a fake "utility model") ───────────────────────────

PASS_JSON = {
    "memories": [
        {"content": "Ali found a sealed chart in the lighthouse.", "kind": "event",
         "importance": 5, "people": ["Ali"], "place": "Lighthouse"},
        {"content": "Ali drinks his tea without sugar.", "kind": "preference", "importance": 3},
    ],
}  # fmt: skip


def fake_model(calls, briefs):
    async def stream(self, model, messages, params):
        prompt = messages[-1].content
        calls.append("\n".join(m.content for m in messages))
        if "Return ONLY a JSON object" in prompt:
            text = json.dumps(PASS_JSON, ensure_ascii=False)
        elif "story so far" in prompt:
            text = "SYNOPSIS: Ali and Ada met at the harbour."
        elif "Summarise this part" in prompt:
            text = "SEGMENT: Ali talked about the chart."
        elif "talked about and did on" in prompt:
            text = "DAY: Ali and Ada went to the lighthouse."
        elif "Which calendar days" in prompt:
            text = json.dumps({"dates": [{"from": "2026-11-12", "to": "2026-11-12"}]})
        else:
            text = "Okay."  # an ordinary chat reply
        yield StreamEvent(text=text)

    return stream


@pytest.fixture
def mem(store, monkeypatch):
    calls: list[str] = []
    briefs: list[dict] = []
    monkeypatch.setattr(EchoProvider, "stream_chat", fake_model(calls, briefs))
    config = Config(
        memory=MemoryConfig(every_exchanges=2, keep_recent_messages=2, summarize_after_tokens=200),
        providers={"local": ProviderConfig(type="openai_compat", base_url="http://localhost:1/v1")},
    )
    registry = ProviderRegistry(config)
    engine = MemoryEngine(config, store, registry)
    chat = ChatService(config, store, registry, engine)
    char = store.add_character("ai", Card(name="Ada", personality="Curious."))
    chat.new_session(model="echo:echo", character_id=char.id)
    chat.set_persona(Card(name="Ali"))
    return chat, engine, calls, briefs


async def drain(agen):
    return [ev async for ev in agen]


async def test_memory_pass_extracts_memories_and_entities(mem):
    chat, engine, calls, _briefs = mem
    await drain(chat.send("We found a chart in the lighthouse!", TurnResult()))
    # one reply: only the "now" note; the memory pass is not due yet (every_exchanges=2)
    assert engine.repo.job_stats() == {"pending": 1}
    await drain(chat.send("I take my tea without sugar, by the way.", TurnResult()))
    assert engine.repo.job_stats().get("pending") == 2
    assert await engine.run_all() >= 1
    scope = engine.scope(chat.require_session())
    contents = [m.content for m in engine.repo.list_memories(scope)]
    assert "Ali found a sealed chart in the lighthouse." in contents
    asked = next(c for c in calls if "Return ONLY a JSON object" in c)
    assert '"scene"' not in asked and "threads" not in asked  # no scene asked for
    await drain(chat.send("one", TurnResult()))
    await drain(chat.send("two", TurnResult()))
    await engine.run_all()
    assert len(engine.repo.list_memories(scope)) == 2  # no duplicates


async def test_recall_brings_related_memories_as_background(mem):
    chat, engine, calls, _briefs = mem
    scope = engine.scope(chat.require_session())
    yesterday = (engine.today() - timedelta(days=1)).isoformat()
    engine.repo.add_memory(scope, "Ali found a sealed chart in the lighthouse.",
                           place="Lighthouse", day=yesterday, importance=0.9)  # fmt: skip
    r = TurnResult()
    await drain(chat.send("Where is the chart we found in the lighthouse?", r))
    assert len(calls) == 1  # no model before the reply
    last = r.context.messages[-1].content
    assert last.startswith("[Background, not part of Ali's message:\nAda remembers:")
    assert f"({yesterday} · Lighthouse) Ali found a sealed chart in the lighthouse." in last
    assert r.recalled == 1
    assert chat.last_user_message().content == "Where is the chart we found in the lighthouse?"


async def test_at_most_a_few_memories_go_into_a_turn(mem):
    chat, engine, _calls, _briefs = mem
    scope = engine.scope(chat.require_session())
    for i in range(12):
        engine.repo.add_memory(scope, f"Ali's cat Pamuk ran away, time number {i}.")
    r = TurnResult()
    await drain(chat.send("Did Pamuk run away again?", r))
    assert 0 < r.recalled <= 5 + 2 + 1  # memories, quotes, a day
    assert r.context.messages[-1].content.count("Pamuk") <= 6


async def test_a_private_chat_gets_no_memory_and_stores_none(mem):
    chat, engine, calls, _briefs = mem
    scope = engine.scope(chat.require_session())
    engine.repo.add_memory(scope, "Ali's cat is called Pamuk.")  # elsewhere: must not leak
    chat.set_private(True)
    store = chat.store

    def snapshot():
        return [
            store.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("memories", "memories_fts", "jobs")
        ]

    before = snapshot()
    r = TurnResult()
    await drain(chat.send("My cat?", r))
    assert "Pamuk" not in calls[-1]
    assert r.recalled == 0 and snapshot() == before
    assert not any(
        k.startswith(("memory_", "reflect_"))
        for (k,) in store.conn.execute("SELECT key FROM kv").fetchall()
    )


async def test_search_finds_memories_by_their_words(mem):
    chat, engine, calls, _briefs = mem
    scope = engine.scope(chat.require_session())
    engine.repo.add_memory(scope, "Ali's cat is called Pamuk.")
    await drain(chat.send("What was my cat called?", TurnResult()))
    assert "Ali's cat is called Pamuk." in calls[-1]


async def test_pinned_memories_are_always_recalled(mem):
    chat, engine, calls, _briefs = mem
    scope = engine.scope(chat.require_session())
    m = engine.repo.add_memory(scope, "Ali's birthday is on 3 March.")
    engine.repo.set_pinned(m.id, True)
    await drain(chat.send("Hi!", TurnResult()))
    assert "birthday is on 3 March" in calls[-1]


async def test_memories_from_an_undone_branch_are_ignored(mem):
    chat, engine, _calls, _briefs = mem
    await drain(chat.send("My name is actually Veli.", TurnResult()))
    source = chat.last_reply()
    scope = engine.scope(chat.require_session())
    engine.repo.add_memory(scope, "The user's name is Veli.", source_message_id=source.id)
    chat.undo()
    await drain(chat.send("something else", TurnResult()))
    cands = await engine.candidates(chat.require_session(), "my name Veli", chat.history(), set())
    assert cands.memories == []


async def test_segment_summaries_replace_dropped_messages_in_the_prompt(mem):
    chat, engine, calls, _briefs = mem
    for i in range(8):
        await drain(chat.send(f"A long message number {i}. " + "word " * 60, TurnResult()))
    await engine.run_all()
    assert engine.repo.summaries(chat.session.id, "segment")
    chat.set_param("context_tokens", "600")
    r = TurnResult()
    await drain(chat.send("now?", r))
    assert "## Story so far" in calls[-1] and "SEGMENT: Ali talked about the chart." in calls[-1]
    assert r.context.dropped > 0 and r.context.story_parts > 0


async def test_day_digest_job(mem):
    chat, engine, _calls, _briefs = mem
    await drain(chat.send("We went to the lighthouse today.", TurnResult()))
    yesterday = (engine.today() - timedelta(days=1)).isoformat()
    chat.store.conn.execute(
        "UPDATE messages SET local_day = ? WHERE session_id = ?", (yesterday, chat.session.id)
    )
    await drain(chat.send("Hello again", TurnResult()))  # schedules the digest
    await engine.run_all()
    assert [d.day for d in engine.repo.summaries(chat.session.id, "day")] == [yesterday]


async def test_failing_model_retries_then_gives_up(mem, monkeypatch):
    chat, engine, _calls, _briefs = mem

    async def garbage(self, model, messages, params):
        yield StreamEvent(text="I cannot do JSON today.")

    await drain(chat.send("one", TurnResult()))
    await drain(chat.send("two", TurnResult()))
    monkeypatch.setattr(EchoProvider, "stream_chat", garbage)
    for _ in range(3):
        await engine.run_all()
        chat.store.conn.execute("UPDATE jobs SET run_after = NULL")  # skip the wait
    assert engine.repo.job_stats().get("failed") == 1
    assert "unreadable" in engine.repo.last_job_error()


async def test_memory_disabled(mem):
    chat, engine, calls, _briefs = mem
    engine.cfg.enabled = False
    await drain(chat.send("one", TurnResult()))
    await drain(chat.send("two", TurnResult()))
    assert engine.repo.job_stats() == {}
    assert len(calls) == 2  # the two replies, nothing else


# ── REPL commands ────────────────────────────────────────────────────────────


async def test_memory_commands(mem, tmp_path, capsys):
    chat, engine, _calls, _briefs = mem
    keys = (
        "We found a chart in the lighthouse\r" "Tea without sugar\r"
        "/memory run\r" "/memory\r" "/memory add Ali's cat is Pamuk\r"
        "/memory pin 1\r" "/memory delete 2\r" "/memory pamuk\r"
        "/recall chart\r" "/summary\r" "/day yesterday\r" "/memory status\r" "/quit\r"
    )  # fmt: skip
    paths = resolve_paths(tmp_path)
    paths.ensure()
    repl = Repl(chat, Translator(), paths, show_stats=True)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text(keys)
        await repl.run([])
    out = ANSI.sub("", capsys.readouterr().out)
    assert "Done (" in out
    assert "Ali found a sealed chart in the lighthouse." in out
    assert "Pinned #1" in out and "Forgot #2" in out
    assert "Ali's cat is Pamuk" in out
    assert "No day summary for 2026-11-12 yet." in out  # the model resolved "yesterday"
    assert "memories (shared across this character's chats)" in out
    assert engine.repo.pinned_ids(engine.scope(chat.require_session())) == [1]


async def test_prompt_command(mem, tmp_path, capsys):
    chat, _engine, _calls, _briefs = mem
    paths = resolve_paths(tmp_path)
    paths.ensure()
    repl = Repl(chat, Translator(), paths, show_stats=False)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text("/prompt\rHi Ada\r/prompt\r/quit\r")
        await repl.run([])
    out = ANSI.sub("", capsys.readouterr().out)
    assert "Nothing sent yet in this chat." in out
    assert "You are Ada in an ongoing one-on-one story with Ali." in out
    assert "messages, about" in out and "tokens." in out
