"""The notes: the selector before a reply, the extractor in the background, the store."""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from chatclient.characters import Card
from chatclient.config import Config, MemoryConfig, ModelsConfig, ProviderConfig
from chatclient.core.chat import ChatService, TurnResult
from chatclient.memory import extractor, selector
from chatclient.memory.embed import VectorIndex, to_blob
from chatclient.memory.engine import MemoryEngine
from chatclient.memory.repo import MemoryRepo, trigram_query
from chatclient.memory.tasks import parse_json
from chatclient.providers.base import ProviderError, StreamEvent
from chatclient.providers.echo import EchoProvider
from chatclient.providers.registry import ProviderRegistry
from chatclient.text import normalize_for_search, text_key
from chatclient.timeutil import utcnow

ANSI = re.compile(r"\x1b\[[0-9;]*m")


@pytest.fixture
def mem(store, monkeypatch):
    """A chat between Ali and Ada whose models are scripted: ``echo:echo`` writes replies,
    ``echo:pick`` is the selector and ``echo:write`` the extractor."""
    m = SimpleNamespace(replies=[], picks=[], writes=[], asked=[], delay=0.0, reply="Okay.")

    async def model(self, model, messages, params):
        prompt = messages[-1].content
        if model == "pick":
            m.asked.append(prompt)
            await asyncio.sleep(m.delay)
            answer = m.picks.pop(0) if m.picks else []
            if isinstance(answer, Exception):
                raise answer
            text = answer if isinstance(answer, str) else json.dumps({"notes": answer})
            yield StreamEvent(text=text, finish_reason="stop")
        elif model == "write":
            answer = m.writes.pop(0) if m.writes else []
            m.asked.append(prompt)
            if callable(answer):
                answer = answer(prompt)
            if isinstance(answer, Exception):
                raise answer
            finish = "stop"
            if isinstance(answer, tuple):
                answer, finish = answer
            text = answer if isinstance(answer, str) else json.dumps({"notes": answer})
            yield StreamEvent(text=text, finish_reason=finish)
        elif "Summarise" in prompt:
            yield StreamEvent(text="SUMMARY of a part.", finish_reason="stop")
        else:
            m.replies.append(list(messages))
            yield StreamEvent(text=m.reply, finish_reason="stop")

    monkeypatch.setattr(EchoProvider, "stream_chat", model)
    config = Config(
        models=ModelsConfig(selector="echo:pick", extractor="echo:write"),
        memory=MemoryConfig(embeddings="off", write_after_tokens=200),
        providers={
            "local": ProviderConfig(type="openai_compat", base_url="http://localhost:1/v1"),
            "cloud": ProviderConfig(type="openai_compat", base_url="https://api.example.com/v1"),
        },
    )
    registry = ProviderRegistry(config)
    m.engine = MemoryEngine(config, store, registry)
    m.chat = ChatService(config, store, registry, m.engine)
    m.char = store.add_character("ai", Card(name="Ada"))
    m.chat.new_session(model="echo:echo", character_id=m.char.id)
    m.chat.set_persona(Card(name="Ali"))
    m.store, m.notes, m.config = store, m.engine.notes, config
    m.scope = lambda: m.engine.scope(m.chat.require_session())
    m.texts = lambda: [n.text for n in m.notes.current(m.scope())]
    return m


@pytest.fixture
def no_room(monkeypatch):
    """No note fits in the prompt by itself: what the selector is for."""
    monkeypatch.setattr("chatclient.memory.engine.NOTES_SHARE", 0)


async def say(m, text):
    r = TurnResult()
    async for _ in m.chat.send(text, r):
        pass
    return r


async def learn(m, text, note, quote=None, **extra):
    """Say something, and have the extractor note it."""
    r = await say(m, text)
    m.writes.append(
        [{"text": note, "message": 1, "quote": quote or text, "replaces": None, **extra}]
    )
    assert m.engine.leave(m.chat.refresh())
    await m.engine.run_all()
    return r


def sent(m) -> str:
    return "\n".join(x.content for x in m.replies[-1])


# ── reading what the models answer ───────────────────────────────────────────


def test_the_selector_can_only_pick_from_the_list():
    assert selector.parse('{"notes": [2, 9, 2, 0, "1", true]}', 3) == [2, 1]
    assert selector.parse('Sure!\n```json\n{"notes": [1,2,3,4],}\n```', 5) == [1, 2, 3]
    assert selector.parse('{"notes": []}', 5) == []
    for bad in ("none", "[1]", '{"notes": null}', ""):
        with pytest.raises(ValueError):  # unreadable is a failure, not "none needed"
            selector.parse(bad, 5)


def test_the_extractors_answer_is_read_forgivingly():
    ok = '{"notes": [{"text": "A.", "message": "[2]", "quote": "a", "replaces": "#3"}, {"text": ""}, 5,]}'
    assert extractor.parse(ok) == [extractor.Draft("A.", 2, "a", 3)]
    cut = (
        '{"notes": [{"text": "A {b}.", "message": 1, "quote": "a", "replaces": null}, {"text": "cu'
    )
    assert [d.text for d in extractor.parse(cut)] == ["A {b}."]  # what came before the cut
    assert extractor.parse('{"notes": []}') == []
    assert extractor.parse("I'd rather not.") is None


def test_a_quote_is_found_word_for_word_only():
    said = "So *yes*, my “old   Cat” is\ncalled Pamuk."
    start, end = extractor.find_quote('my "old cat" is called pamuk', said)
    assert said[start:end] == "my “old   Cat” is\ncalled Pamuk"
    assert extractor.find_quote("my cat is called Pamuk", said) is None  # a word left out
    assert extractor.find_quote("called Pam", said) is None  # half a word
    assert extractor.find_quote('"" ', said) is None


def test_helpers():
    assert parse_json("no json here") is None
    q = trigram_query("Lighthouses")
    assert '"lig"' in q and '"use"' in q and " OR " in q
    assert text_key("Ali's cat is Zoë.") == text_key("ali’s cat is zoe")
    idx = VectorIndex()
    idx.load("m", [(1, to_blob([1, 0])), (2, to_blob([1, 0.1])), (3, to_blob([0, 1]))])
    assert idx.search([1, 0], {2, 3}) == [2, 3]
    assert idx.search([1, 0, 0], {1}) == []  # another model's size: ignored


# ── 1. the notes that go with a reply ────────────────────────────────────────


async def test_a_chat_picked_up_again_knows_its_past_and_a_new_one_starts_fresh(mem):
    mem.engine.set_model("selector", "off")
    old = mem.chat.require_session()
    await learn(mem, "My cat is called Pamuk, she is grey.", "Ali has a cat, Pamuk.")
    mem.notes.add(mem.scope(), "Ali broke his arm.", day="2026-11-01")
    await say(mem, "word " * 1500)
    mem.asked.clear()
    mem.chat.new_session(model="echo:echo", character_id=mem.char.id)
    await say(mem, "Hello!")
    assert "Pamuk" not in sent(mem) and "arm" not in sent(mem) and mem.texts() == []
    mem.chat.open_session(old.id)
    mem.chat.set_param("context_tokens", "1600")
    r = await say(mem, "Hello again!")
    system = mem.replies[-1][0].content
    assert r.context.dropped > 0  # what was said is off screen, the notes are not
    assert "Ali has a cat, Pamuk. Ali: “My cat is called Pamuk, she is grey.”" in system
    assert "- Ali broke his arm." in system
    assert mem.replies[-1][-1].content == "Hello again!"


async def test_a_note_from_a_message_on_screen_is_not_sent_twice(mem):
    await learn(mem, "My cat is called Pamuk.", "Ali has a cat, Pamuk.")
    await say(mem, "Hello!")
    assert "Ali has a cat, Pamuk." not in sent(mem)


async def test_when_not_all_fit_the_newest_go_and_the_selector_sees_the_rest(mem):
    first = mem.notes.add(mem.scope(), "Ali buried a chest in the garden.")
    pinned = mem.notes.add(mem.scope(), "Ali is allergic to nuts.")
    mem.notes.pin(pinned.id, True)
    for i in range(80):
        mem.notes.add(mem.scope(), f"Ali sold basket number {i} on a Monday.")
    mem.chat.set_param("context_tokens", "2000")
    mem.picks.append([1])
    r = await say(mem, "Shall we dig up the chest?")
    system = mem.replies[-1][0].content
    assert "allergic to nuts" in system and "basket number 79 " in system
    assert "basket number 0 " not in system and first.text not in system
    assert "basket number 79 " not in mem.asked[0]  # already sent
    assert first.text in mem.replies[-1][-1].content and r.recalled == 1
    kept = mem.chat.last_reply().meta["notes"]  # which ones, kept with the reply
    assert kept["picked"] == [first.id] and pinned.id in kept["sent"]
    assert first.id not in kept["sent"]


async def test_a_corrected_note_goes_without_the_old_words(mem):
    await learn(mem, "I live in Leeds.", "Ali has a house.")
    line = lambda: mem.engine.note_line(mem.chat.session, mem.notes.current(mem.scope())[0])  # noqa: E731
    assert line().endswith("Ali has a house. Ali: “I live in Leeds.”")
    mem.notes.edit(1, "Ali grew up in Bristol.")
    assert line().endswith("Ali grew up in Bristol.")


# ── the selector, for the notes that don't fit ───────────────────────────────


@pytest.mark.usefixtures("no_room")
async def test_only_the_picked_note_reaches_the_reply(mem):
    mem.notes.add(mem.scope(), "Ali's cat is called Pamuk.", day="2026-11-01")
    mem.notes.add(mem.scope(), "Ali has a thick white book.")
    mem.picks.append([2])
    r = await say(mem, "Where is that white book?")
    last = mem.replies[-1][-1].content
    assert last == (
        "[Background, not part of Ali's message:\nAda remembers:\n"
        "- Ali has a thick white book.]\n\nWhere is that white book?"
    )
    assert "Pamuk" not in sent(mem) and r.recalled == 1
    assert "1. Ali's cat is called Pamuk." in mem.asked[0]


@pytest.mark.usefixtures("no_room")
async def test_nothing_picked_means_nothing_added(mem):
    mem.notes.add(mem.scope(), "Ali has a thick white book.")
    r = await say(mem, "I read a good book yesterday.")
    assert mem.replies[-1][-1].content == "I read a good book yesterday."
    assert "white book" not in sent(mem) and r.recalled == 0


async def test_without_notes_the_selector_is_not_asked(mem):
    await say(mem, "hello")
    assert mem.asked == []


@pytest.mark.usefixtures("no_room")
async def test_the_selector_sees_the_talk_and_the_notes_used_before(mem):
    mem.notes.add(mem.scope(), "Ali has a thick white book.")
    mem.picks += [[1], [1]]
    mem.reply = "The white one? On the shelf."
    await say(mem, "Where is my book?")
    await say(mem, "And who put it there?")
    asked = mem.asked[-1]
    assert "Ali: Where is my book?\nAda: The white one? On the shelf." in asked
    assert "had these notes in mind: 1." in asked
    assert asked.index("thick white book") < asked.index("who put it there")
    assert "white book" in mem.replies[-1][-1].content


@pytest.mark.usefixtures("no_room")
async def test_a_slow_selector_doesnt_hold_up_the_reply(mem):
    """The reply goes out without it; the late pick serves the next message."""
    mem.notes.add(mem.scope(), "Ali has a thick white book.")
    mem.engine.set_wait(0.05)
    mem.delay = 0.15
    mem.picks += [[1], []]
    assert (await say(mem, "Where is my book?")).recalled == 0
    await asyncio.sleep(0.2)
    assert (await say(mem, "Well?")).recalled == 1
    await asyncio.sleep(0.2)
    assert (await say(mem, "Thanks.")).recalled == 0  # used once, not dragged along
    await mem.engine.aclose()


@pytest.mark.usefixtures("no_room")
async def test_never_waiting(mem):
    mem.notes.add(mem.scope(), "Ali has a thick white book.")
    mem.engine.set_wait(0)
    mem.picks += [[1], []]
    assert (await say(mem, "Where is my book?")).recalled == 0
    await asyncio.sleep(0.02)
    assert (await say(mem, "Well?")).recalled == 1
    with pytest.raises(ValueError):
        mem.engine.set_wait(-1)
    await mem.engine.aclose()


@pytest.mark.usefixtures("no_room")
async def test_a_late_pick_for_an_undone_message_is_dropped(mem):
    mem.notes.add(mem.scope(), "Ali has a thick white book.")
    mem.engine.set_wait(0)
    mem.picks += [[1], []]
    await say(mem, "Where is my book?")
    await asyncio.sleep(0.02)
    mem.chat.undo()
    assert (await say(mem, "Hello.")).recalled == 0
    await mem.engine.aclose()


@pytest.mark.usefixtures("no_room")
async def test_another_reply_to_the_same_message_uses_the_same_pick(mem):
    mem.notes.add(mem.scope(), "Ali has a thick white book.")
    mem.picks.append([1])
    await say(mem, "Where is my book?")
    async for _ in mem.chat.regenerate(TurnResult()):
        pass
    assert len(mem.asked) == 1 and "white book" in mem.replies[-1][-1].content


@pytest.mark.usefixtures("no_room")
async def test_a_failing_selector_recalls_only_pinned_notes(mem):
    pinned = mem.notes.add(mem.scope(), "Ali is allergic to nuts.")
    mem.notes.pin(pinned.id, True)
    mem.notes.add(mem.scope(), "Ali has a thick white book.")
    mem.picks += [ProviderError("down"), "no idea", ProviderError("down")]
    for _ in range(3):
        await say(mem, "Where is my book?")
        assert "Ali is allergic to nuts." in mem.replies[-1][0].content
        assert "white book" not in sent(mem)
    assert "allergic" not in mem.asked[0]  # always there: nothing to pick
    assert mem.engine.struggling and "down" in mem.engine.last_failure
    await say(mem, "hello")
    assert not mem.engine.struggling  # one good answer clears it


@pytest.mark.usefixtures("no_room")
async def test_without_a_selector_only_pinned_notes_go_along(mem):
    mem.engine.set_model("selector", "off")
    note = mem.notes.add(mem.scope(), "Ali has a thick white book.")
    await say(mem, "Where is my book?")
    assert mem.asked == [] and "white book" not in sent(mem)
    mem.notes.pin(note.id, True)
    await say(mem, "Where is my book?")
    system = mem.replies[-1][0].content
    assert "## What Ada remembers\n" in system and "\n- Ali has a thick white book." in system


@pytest.mark.usefixtures("no_room")
async def test_a_note_from_a_message_on_screen_is_not_offered(mem):
    await learn(mem, "My cat is called Pamuk.", "Ali's cat is called Pamuk.")
    mem.asked.clear()
    await say(mem, "What is my cat called?")
    assert mem.asked == []  # the message itself is right there in the prompt
    mem.chat.set_param("context_tokens", "600")
    mem.picks.append([1])
    await say(mem, "What is my cat called?")
    assert "called Pamuk" in mem.replies[-1][-1].content  # no room for that message now


@pytest.mark.usefixtures("no_room")
async def test_a_long_list_is_shortened_by_search(mem):
    for i in range(60):
        mem.notes.add(mem.scope(), f"Ali met person number {i} at the market.")
    wanted = mem.notes.add(mem.scope(), "Maren's grandfather buried a chest in the garden.")
    for i in range(60):
        mem.notes.add(mem.scope(), f"Ali sold basket number {i} on a Monday.")
    await say(mem, "Shall we dig up the chest?")
    listed = re.findall(r"^\d+\. ", mem.asked[0], re.M)
    assert len(listed) == 40 and wanted.text in mem.asked[0]


@pytest.mark.usefixtures("no_room")
async def test_search_by_meaning_after_indexing(mem):
    class Embedder:
        name = "fake"

        async def embed(self, texts):
            words = (("sad", "awful", "rough"), ("market", "basket"))
            return [
                [float(sum(normalize_for_search(t).count(w) for w in ws)) for ws in words] + [0.01]
                for t in texts
            ]

    mem.engine.embedder, mem.engine.semantic = Embedder(), "waiting"
    wanted = mem.notes.add(mem.scope(), "Ali was very sad when he lost his father.")
    for i in range(100):
        mem.notes.add(mem.scope(), f"Ali sold basket {i} at the market.")
    mem.engine.index_soon()
    await mem.engine.run_all()
    assert mem.engine.semantic == "ready"
    assert mem.notes.without_vector("fake", 200) == []  # more than one batch
    await say(mem, "Remember my rough night?")  # no word in common
    assert wanted.text in mem.asked[-1]


# ── 2. the extractor ────────────────────────────────────────────────────────────


async def test_notes_are_made_after_enough_text(mem):
    await say(mem, "Hi.")
    assert mem.engine.repo.job_stats() == {}
    mem.writes.append([{"text": "Ali has a boat.", "message": 3, "quote": "I have a boat",
                        "replaces": None}])  # fmt: skip
    await say(mem, "I have a boat. " + "It is a long story. " * 40)
    assert mem.engine.repo.job_stats() == {"pending": 1}
    await mem.engine.run_all()
    (note,) = mem.notes.current(mem.scope())
    assert (note.text, note.quote, note.said_by) == ("Ali has a boat.", "I have a boat", "user")
    assert note.source_uuid == mem.chat.last_user_message().uuid  # looked up, not told
    asked = mem.asked[-1]
    assert "] Ali: Hi." in asked and "] Ada: Okay." in asked
    await say(mem, "Bye.")
    assert mem.engine.repo.job_stats() == {}  # read once


async def test_leaving_the_chat_reads_the_rest(mem):
    await say(mem, "My cat is called Pamuk.")
    mem.writes.append([{"text": "Ali's cat is called Pamuk.", "message": 1,
                        "quote": "My cat is called Pamuk", "replaces": None}])  # fmt: skip
    left = mem.scope()
    mem.chat.new_session(model="echo:echo", character_id=mem.char.id)
    await mem.engine.run_all()
    assert [n.text for n in mem.notes.current(left)] == ["Ali's cat is called Pamuk."]
    mem.chat.close()  # nothing said in the new one
    assert mem.engine.repo.job_stats() == {}


async def test_a_note_without_evidence_is_dropped(mem):
    await say(mem, "My cat is called Pamuk.")
    mem.writes.append([
        {"text": "Ali's cat is grey.", "message": 1, "quote": "my cat is grey", "replaces": None},
        {"text": "Ali has a cat.", "message": 2, "quote": "My cat", "replaces": None},
        {"text": "Ali is at home.", "message": 1, "quote": "", "replaces": None},
    ])  # fmt: skip
    mem.chat.close()
    await mem.engine.run_all()
    (note,) = mem.notes.current(mem.scope())  # the second: found in the other message
    assert note.text == "Ali has a cat." and note.said_by == "user"


async def test_a_change_replaces_the_older_note(mem):
    await learn(mem, "I live in Leeds.", "Ali lives in Leeds.")
    old = mem.notes.current(mem.scope())[0]
    mem.notes.pin(old.id, True)
    await learn(mem, "I moved to Bristol.", "Ali lives in Bristol.", replaces=1)
    assert "1. Ali lives in Leeds." in mem.asked[-1]
    assert mem.texts() == ["Ali lives in Bristol."]
    assert mem.notes.current(mem.scope())[0].pinned  # what is pinned stays pinned
    listed = {n.text: n for n in mem.notes.listed(mem.scope())}
    assert listed["Ali lives in Leeds."].outdated  # kept, and can come back
    mem.notes.restore(old.id)
    assert "Ali lives in Leeds." in mem.texts()


async def test_the_users_own_wording_is_never_replaced(mem):
    await learn(mem, "I live in Leeds.", "Ali lives in Leeds.")
    mem.notes.edit(1, "Ali grew up in Leeds.")
    await learn(mem, "I moved to Bristol.", "Ali lives in Bristol.", replaces=1)
    assert mem.texts() == ["Ali grew up in Leeds.", "Ali lives in Bristol."]


async def test_undoing_a_message_hides_its_note_and_brings_back_the_old_one(mem):
    await learn(mem, "I live in Leeds.", "Ali lives in Leeds.")
    await learn(mem, "I moved to Bristol.", "Ali lives in Bristol.", replaces=1)
    mem.chat.undo()
    assert mem.texts() == ["Ali lives in Leeds."]
    assert mem.notes.get(mem.scope(), 2) is None


async def test_a_deleted_note_and_its_older_version_stay_gone(mem):
    await learn(mem, "I live in Leeds.", "Ali lives in Leeds.")
    await learn(mem, "I moved to Bristol.", "Ali lives in Bristol.", replaces=1)
    mem.notes.delete(2)
    assert mem.texts() == []  # the old address doesn't come back
    row = mem.store.conn.execute("SELECT text, quote FROM notes WHERE id = 2").fetchone()
    assert tuple(row) == ("", "")  # really gone
    await learn(mem, "As I said, Bristol.", "Ali lives in Bristol.")
    assert mem.texts() == []  # not noted again


async def test_a_continued_reply_is_read_again_without_doubles(mem):
    mem.reply = "I was born in Izmir."
    await say(mem, "Tell me about you.")
    born = {"text": "Ada was born in Izmir.", "message": 2, "quote": "born in Izmir", "replaces": None}  # fmt: skip
    mem.writes.append([born])
    mem.engine.leave(mem.chat.refresh())
    await mem.engine.run_all()
    mem.reply = "I left at ten."
    async for _ in mem.chat.continue_reply(TurnResult()):
        pass
    again = {"text": "Ada comes from Izmir.", "message": 1, "quote": "I was born in Izmir", "replaces": None}  # fmt: skip
    left = {"text": "Ada left Izmir at ten.", "message": 1, "quote": "left at ten", "replaces": None}  # fmt: skip
    mem.writes.append([again, left])
    assert mem.engine.leave(mem.chat.refresh())
    await mem.engine.run_all()
    assert mem.texts() == ["Ada was born in Izmir.", "Ada left Izmir at ten."]


async def test_an_old_chat_is_not_read_in_bulk(mem):
    mem.engine.set_model("extractor", "off")
    await say(mem, "An old secret.")
    mem.engine.set_model("extractor", "echo:write")
    await say(mem, "Something new.")
    mem.engine.leave(mem.chat.refresh())
    await mem.engine.run_all()
    asked = mem.asked[-1]
    new = asked[asked.index("New messages:") :]
    assert "Something new." in new and "An old secret." not in new


async def test_a_declined_stretch_is_split_once_then_passed_over(mem):
    await say(mem, "My cat is called Pamuk.")
    ok = [{"text": "Ali likes tea.", "message": 1, "quote": "I like tea", "replaces": None}]
    await say(mem, "I like tea.")
    mem.writes += [("", "content_filter"), ("", "content_filter"), ok]
    mem.engine.leave(mem.chat.refresh())
    await mem.engine.run_all()
    assert mem.texts() == ["Ali likes tea."]  # the other half was fine
    assert mem.engine.skipped == 2  # and it is said how much wasn't read
    assert not mem.engine.leave(mem.chat.refresh())


async def test_without_a_connection_nothing_is_lost(mem):
    await say(mem, "My cat is called Pamuk.")
    mem.writes += [ProviderError("no network")] * 3
    mem.engine.leave(mem.chat.refresh())
    for _ in range(3):
        await mem.engine.run_all()
        mem.store.conn.execute("UPDATE jobs SET run_after = NULL")  # skip the wait
    assert mem.engine.struggling and "no network" in mem.engine.repo.last_job_error()
    assert mem.engine.skipped == 0
    await learn(mem, "He is grey.", "Ali's cat is called Pamuk.", "My cat is called Pamuk")
    assert mem.texts() == ["Ali's cat is called Pamuk."] and not mem.engine.struggling


async def test_a_long_backlog_is_read_in_parts(mem):
    for i in range(6):
        await say(mem, f"Message {i}. " + "It is a long story. " * 40)
    mem.asked.clear()
    mem.engine.leave(mem.chat.refresh())
    await mem.engine.run_all()
    assert len(mem.asked) == 6
    assert not mem.notes.unread(mem.chat.session.uuid, mem.chat.history())


async def test_a_change_made_while_the_extractor_works_wins(mem):
    await learn(mem, "I live in Leeds.", "Ali lives in Leeds.")

    def user_edits_meanwhile(_prompt):
        mem.notes.edit(1, "Ali grew up in Leeds.")
        return [{"text": "Ali lives in Bristol.", "message": 1, "quote": "Bristol", "replaces": 1}]

    await say(mem, "Now it's Bristol.")
    mem.writes.append(user_edits_meanwhile)
    mem.engine.leave(mem.chat.refresh())
    await mem.engine.run_all()
    assert mem.texts() == ["Ali grew up in Leeds.", "Ali lives in Bristol."]


async def test_a_chat_made_private_while_the_extractor_works_leaves_nothing(mem):
    await say(mem, "My cat is called Pamuk.")

    def goes_private(_prompt):
        mem.chat.set_private(True)
        return [{"text": "Ali has a cat.", "message": 1, "quote": "My cat", "replaces": None}]

    mem.writes.append(goes_private)
    mem.engine.leave(mem.chat.refresh())
    await mem.engine.run_all()
    assert mem.store.conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 0


async def test_only_a_model_on_this_computer_is_interrupted(mem, monkeypatch):
    mem.engine._running = "notes"
    mem.engine.set_model("extractor", "cloud:m")
    assert not mem.engine.interruptible  # stopping it would only pay for it twice
    mem.engine.set_model("extractor", "local:m")
    assert mem.engine.interruptible
    mem.engine._running = "segment"
    mem.engine.set_model("extractor", "cloud:m")
    assert mem.engine.interruptible


# ── private chats, and whose notes they are ──────────────────────────────────


async def test_a_private_chat_reaches_no_memory_model(mem):
    mem.notes.add(mem.scope(), "Ali has a thick white book.")
    other = mem.chat.require_session()
    mem.chat.new_session(model="echo:echo", character_id=mem.char.id)
    mem.chat.set_private(True)
    await say(mem, "A secret about my white book. " * 40)
    mem.chat.close()
    await mem.engine.run_all()
    assert mem.asked == [] and "thick white book" not in sent(mem)
    mem.chat.set_private(False)  # from now on
    await say(mem, "Hello again.")
    mem.engine.leave(mem.chat.refresh())
    await mem.engine.run_all()
    assert mem.asked and not any("secret" in a for a in mem.asked)  # not even as context
    assert other.id != mem.chat.require_session().id


async def test_notes_belong_to_their_chat(mem):
    first = mem.chat.require_session().id
    mem.notes.add(mem.scope(), "Ali's cat is called Pamuk.")
    bob = mem.store.add_character("ai", Card(name="Bob"))
    mem.chat.new_session(model="echo:echo", character_id=bob.id)
    assert mem.texts() == [] and mem.notes.get(mem.scope(), 1) is None
    mem.chat.new_session(model="echo:echo")
    note = mem.notes.add(mem.scope(), "Ali likes tea.")
    mem.notes.pin(note.id, True)
    await say(mem, "hi")
    system = mem.replies[-1][0].content
    assert "## Keep in mind\n" in system and "\n- Ali likes tea." in system
    mem.chat.new_session(model="echo:echo")
    assert mem.texts() == []
    mem.chat.open_session(first)
    assert mem.texts() == ["Ali's cat is called Pamuk."]


async def test_deleting_a_chat_deletes_its_notes_only(mem):
    await learn(mem, "My cat is called Pamuk.", "Ali's cat is called Pamuk.")
    first = mem.chat.require_session().id
    mem.chat.new_session(model="echo:echo", character_id=mem.char.id)
    await learn(mem, "I like tea.", "Ali likes tea.")
    mem.chat.delete_session(first)
    assert mem.texts() == ["Ali likes tea."]
    assert mem.store.conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 1
    mem.store.delete_character(mem.char.id)
    for table in ("notes", "notes_fts"):
        assert mem.store.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


# ── models are chosen, never assumed ─────────────────────────────────────────


async def test_nothing_runs_until_a_model_is_chosen(mem):
    mem.config.models.selector = mem.config.models.extractor = ""
    assert mem.engine.undecided()
    await say(mem, "My cat is called Pamuk. " * 60)
    assert mem.asked == [] and mem.engine.repo.job_stats() == {}
    mem.engine.set_model("extractor", "off")
    assert not mem.engine.undecided()  # turned off on purpose: no reminder
    with pytest.raises(ProviderError):
        mem.engine.set_model("selector", "nosuch:model")


# ── the story so far ───────────────────────────────────────────────


async def test_segment_summaries_replace_dropped_messages_in_the_prompt(mem):
    mem.engine.cfg.keep_recent_messages, mem.engine.cfg.summarize_after_tokens = 2, 200
    for i in range(8):
        await say(mem, f"A long message number {i}. " + "word " * 60)
    await mem.engine.run_all()
    assert mem.engine.repo.summaries(mem.chat.session.id, "segment")
    mem.chat.set_param("context_tokens", "600")
    r = await say(mem, "now?")
    assert "## Story so far" in sent(mem) and "SUMMARY of a part." in sent(mem)
    assert r.context.dropped > 0 and r.context.story_parts > 0


def test_job_queue(store):
    s = store.create_session(None)
    repo = MemoryRepo(store)
    assert repo.enqueue(s.id, "notes") and not repo.enqueue(s.id, "notes")  # deduped
    assert repo.enqueue(s.id, "segment") and repo.enqueue(None, "index")
    assert repo.next_job().kind == "index"  # cheapest first
    job = repo.next_job()
    assert job.kind == "notes"
    repo.release_job(job.id)
    assert repo.next_job().id == job.id  # back in the queue
    repo.fail_job(job.id, "boom", retry_after="9999-01-01T00:00:00+00:00", give_up=False)
    assert repo.next_job().kind == "segment"  # the failed one waits for its retry time
    repo.reset_stale_jobs()
    assert repo.job_stats()["pending"] == 3


# ── commands ─────────────────────────────────────────────────────────────────


async def test_memory_commands(mem, tmp_path, capsys):
    from tests.test_repl import run_script

    await learn(mem, "My cat is called Pamuk.", "Ali's cat is called Pamuk.")
    mem.picks.append([1])
    await run_script(
        mem.chat, tmp_path,
        "/memory add Ali likes tea\r/memory show 1\r/memory edit 1 Ali's cat Pamuk is grey\r"
        "/memory pin 2\r/recall which cat\r/memory delete 2\r/memory grey\r/memory show 99\r"
        "/memory wait 0,5\r/memory extractor local:small\r/memory selector off\r/memory status\r"
        "/memory\r/quit\r",
    )  # fmt: skip
    out = " ".join(ANSI.sub("", capsys.readouterr().out).split())
    assert "Remembered (#2)." in out
    assert "From what Ali said: “My cat is called Pamuk.”" in out
    assert "Your wording stays" in out and "Pinned #2" in out and "Forgot #2." in out
    assert "No memory #99." in out
    assert "at most 0.5 s" in out and mem.engine.wait == 0.5
    assert "small local model can misread" in out
    assert "1 notes (this chat only)" in out
    assert "No selector model" in out
    assert mem.texts() == ["Ali's cat Pamuk is grey"]


async def test_prompt_command(mem, tmp_path, capsys):
    from tests.test_repl import run_script

    await run_script(mem.chat, tmp_path, "/prompt\rHi Ada\r/prompt\r/quit\r")
    out = ANSI.sub("", capsys.readouterr().out)
    assert "Nothing sent in this chat since the app was opened." in out
    assert "You are Ada in an ongoing one-on-one story with Ali." in out
    assert "messages, about" in out and "tokens." in out
    assert "Notes that went" not in out  # there were none


async def test_prompt_names_the_notes_also_after_a_restart(mem, tmp_path, capsys):
    from tests.test_repl import run_script

    note = mem.notes.add(mem.scope(), "Ali likes tea.")
    await say(mem, "Hi Ada")
    mem.chat._last_prompt = None  # as when the app is opened again
    await run_script(mem.chat, tmp_path, "/prompt\r/quit\r")
    out = ANSI.sub("", capsys.readouterr().out)
    assert f"Notes that went with the last reply: #{note.id}\n" in out


# ── from the memories of older versions ──────────────────────────────────────


def test_only_what_the_user_kept_comes_along(tmp_path):
    """Pinned and hand-written memories become notes; the rest stays in the old table."""
    import sqlite3

    from chatclient import storage

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path, isolation_level=None)
    conn.row_factory = sqlite3.Row
    for i, migration in enumerate(storage.MIGRATIONS[:8], 1):
        migration(conn)
        conn.execute(f"PRAGMA user_version = {i}")
    now = utcnow().isoformat()
    conn.execute(
        "INSERT INTO sessions(id, uuid, created_at, updated_at) VALUES (1, 'chat', ?, ?)",
        (now, now),
    )
    rows = [
        ("Written by hand.", 0.8, 0, None, None, None),
        ("Pinned by the user.", 0.5, 1, 7, "user", None),
        ("Made by the old engine.", 0.8, 0, 7, "user", None),
        ("Pinned, but outdated.", 0.5, 1, 7, "user", 2),
    ]
    for text, importance, pinned, source, said_by, superseded in rows:
        conn.execute(
            "INSERT INTO memories(session_id, content, importance, pinned, source_message_id, "
            "said_by, superseded_by, created_at) VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
            (text, importance, pinned, source, said_by, superseded, now),
        )
    conn.execute("INSERT INTO jobs(session_id, kind, created_at, updated_at) VALUES (1, 'now', '', '')")  # fmt: skip
    conn.close()
    store = storage.Store(path)
    from chatclient.memory.notes import NoteStore, Scope

    notes = NoteStore(store).current(Scope("chat"))
    assert [(n.text, n.pinned, n.locked) for n in notes] == [
        ("Written by hand.", False, True), ("Pinned by the user.", True, True),
    ]  # fmt: skip
    assert store.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 4  # untouched
    assert MemoryRepo(store).job_stats() == {}
    store.close()


async def test_memory_models_come_from_the_same_list(mem, tmp_path, monkeypatch, capsys):
    from test_panel import make_repl

    repl = make_repl(mem.chat, tmp_path)
    seen = []

    async def list_models(names=None, timeout=8.0):
        return {"echo": ["echo", "other"]}

    async def pick(title, items, current=None, typed=""):
        seen.append([i.value for i in items])
        return seen[-1][choice]

    monkeypatch.setattr(mem.chat.registry, "list_models", list_models)
    monkeypatch.setattr(repl, "pick", pick)
    choice = 1
    await repl.memory_command("selector")
    assert seen[0][0] == "off" and mem.engine.model_spec("selector") == "echo:echo"
    choice = 0
    await repl.memory_command("selector")
    assert mem.engine.model_spec("selector") is None
    seen.clear()
    await repl.memory_command("status")  # only shows them
    assert seen == []
