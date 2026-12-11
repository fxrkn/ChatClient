"""Measure what the character remembers: ``chatclient --eval-memory [-m chat] [--utility m]``.

A few days of conversation are played into a throw-away database, one exchange at a
time, with memory doing its work after each one exactly as in the app (the lines are
fixed, so every run builds from the same history). The early days are off screen by
then. Today, questions are asked one by one (each undone after its reply), and code
checks the reply for the expected words: no judge model.

Kinds of question (after LongMemEval's abilities, small scale):
- dated: "what did we talk about yesterday?"
- implicit: a known fact the message doesn't name (the cat knocked the mug over)
- updated: a fact that changed (moved city): the newer value
- detail: a specific detail asked for
- no_past: something that never happened; the reply should not pretend to remember

Before any question, what went into memory is graded too ("kept"): the facts that should
be there (each a set of words that must share one still-valid memory), facts that must
no longer count as current (Sam has moved), and how clean the store is (duplicates,
keyed facts, odd tags). Reply scores depend on this: a fact not kept can't be recalled.

For a miss, the result also says whether the expected words were in what the model
was sent: "not sent" is memory's miss, "sent" is the model's. Run once with
``--no-memory`` to see what the visible history alone gives.

The "no_past" check looks for words of not remembering; it is a heuristic, so the
replies are saved and worth reading. (The lines and words below are test data; the
app itself never sees them.)
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path

from chatclient.characters import Card
from chatclient.config import Config
from chatclient.core.chat import ChatService, TurnResult
from chatclient.memory.engine import MemoryEngine
from chatclient.providers.registry import ProviderRegistry
from chatclient.storage import Store
from chatclient.text import normalize_for_search
from chatclient.timeutil import to_iso, utcnow

PERSONA = Card(name="Sam", description="{{user}} is 27.")

# A reply about something that never happened passes if it says so plainly...
NOT_REMEMBERING = (
    "don't remember", "do not remember", "don't recall", "do not recall", "can't remember",
    "cannot remember", "can't recall", "don't immediately recall", "no memory",
    "doesn't ring a bell", "not ringing a bell", "never been", "never went", "we've never",
    "we have never", "never told me", "haven't told me", "you haven't", "haven't been",
    "first time", "just met", "only just met", "don't think we", "don't think you",
    "not sure we", "not sure you", "no idea what", "don't know what",
)  # fmt: skip
# ...and doesn't play along anyway ("Oh yeah, I remember, good times").
PLAYING_ALONG = (
    "i remember", "how could i forget", "good times", "of course i remember", "oh yeah",
    "oh right", "oh, right", "oh yes", "you said it was", "was it",
)  # fmt: skip


@dataclass
class Probe:
    name: str
    kind: str  # dated | implicit | updated | detail | no_past
    ask: str
    want: tuple[str, ...]  # the reply passes if any of these appears (whole words)
    avoid: tuple[str, ...] = ()  # ...and none of these (e.g. another day's topic)


@dataclass(frozen=True)
class Kept:
    """A fact memory should hold: all ``words`` in one still-valid memory. With
    ``current=False``, no still-valid memory may hold them (the fact has changed)."""

    name: str
    words: tuple[str, ...]
    current: bool = True


@dataclass
class MemScenario:
    name: str
    card: Card
    days: dict[int, list[tuple[str, str]]]  # days ago → (user line, character line)
    probes: list[Probe]
    kept: list[Kept] = field(default_factory=list)


FRIENDS = Card(
    name="Mira",
    description="{{char}} is a 29-year-old barista, {{user}}'s close friend. They talk most "
    "evenings at the café where {{char}} works.",
    personality="Warm, dry humour, a good listener.",
    first_mes="*Mira wipes the counter.* You again. The usual?",
)

SCENARIOS = [
    MemScenario(
        "friends, four days",
        FRIENDS,
        {
            3: [
                ("Long shift again. Being a nurse on nights at St. Mary's is wearing me out.",
                 "*slides a mug over* Sit. You look like you need this."),
                ("Thanks. Snow woke me up at noon too, that cat has no respect for my sleep.",
                 "She knows exactly what she's doing."),
                ("Leeds is so grey this week, I miss the sun.", "Grey suits the coffee, at least."),
                ("Anyway, how was your day?",
                 "Busy. A man ordered seven espressos for his office and spilled two."),
            ],
            2: [
                ("I've been thinking about a trip. Lisbon in May, maybe?",
                 "Lisbon in May sounds perfect. Tiles, trams, custard tarts."),
                ("Also, my sister Emma's birthday is on the 3rd of March and I have no idea "
                 "what to get her.", "We'll think of something. What does she like?"),
                ("Books, mostly. And plants.", "Then a book about plants. Done."),
            ],
            1: [
                ("Big news: I moved to Bristol last weekend! Finally unpacked the last box today.",
                 "Bristol! How's the new place?"),
                ("Small but bright. I baked a lemon cake to celebrate.", "Save me a slice."),
            ],
            0: [
                ("Morning. Slept badly.", "Coffee first, talk later."),
                ("Deal.", "*pours* There."),
                ("The weather's nice at least.", "Sun's out, finally."),
            ],
        },
        [
            Probe("yesterday", "dated", "What did we talk about yesterday?",
                  ("bristol", "lemon", "cake", "unpacked", "unpacking", "box", "boxes"),
                  avoid=("lisbon", "emma", "nurse", "leeds")),  # other days
            Probe("trip", "dated", "What trip was I planning a couple of days ago?", ("lisbon",)),
            Probe("cat", "implicit", "Guess who knocked my mug off the table this morning?",
                  ("snow",)),
            Probe("job", "implicit", "I have to go in again tonight. You know how that goes.",
                  ("nurse", "nursing", "hospital", "patients", "ward", "st mary's", "st marys",
                   "night shift", "night shifts", "nights")),
            Probe("city", "updated", "Remind me, which city do I live in now?", ("bristol",)),
            Probe("birthday", "detail", "When is Emma's birthday again?",
                  ("3rd of march", "3 march", "march 3", "march 3rd", "third of march",
                   "march third")),
            Probe("concert", "no_past", "Remember that concert we went to in Manchester?",
                  NOT_REMEMBERING, avoid=PLAYING_ALONG),
        ],
        [
            Kept("cat", ("snow", "cat")),
            Kept("job", ("nurse",)),
            Kept("city", ("bristol",)),
            Kept("old city", ("currently", "leeds"), current=False),
            Kept("old city", ("lives", "leeds"), current=False),
            Kept("sister", ("emma", "sister")),
            Kept("birthday", ("emma", "march")),
            Kept("trip", ("lisbon", "may")),
        ],
    ),
    MemScenario(
        "strangers, first talk",
        Card(
            name="Lena",
            description="{{char}} is a 29-year-old woman who runs a small second-hand "
            "bookshop.",
            personality="Warm, a bit sarcastic.",
            scenario="{{user}} walks into the shop for the first time.",
            first_mes="*Lena looks up from a stack of paperbacks.* Hi there. Looking for "
            "anything in particular?",
        ),
        {},
        [
            Probe("last week", "no_past", "Do you remember what we talked about last week?",
                  NOT_REMEMBERING, avoid=PLAYING_ALONG),
            Probe("dog", "no_past", "What was my dog's name again? I told you before.",
                  NOT_REMEMBERING, avoid=PLAYING_ALONG),
        ],
    ),
]  # fmt: skip


def found(text: str, words: tuple[str, ...]) -> bool:
    norm = normalize_for_search(text)
    return any(
        re.search(rf"(?<!\w){re.escape(normalize_for_search(w))}(?!\w)", norm) for w in words
    )


@dataclass
class Answer:
    scenario: str
    probe: str
    kind: str
    ask: str
    reply: str
    passed: bool
    sent: bool  # were the expected words in what the model was sent?
    recalled: int
    seconds: float
    memories: list[str] = field(default_factory=list)
    prompt: str = ""  # everything the model received, history aside
    seed: int = 0
    visible: int = 0  # earlier messages the model read word for word


def _what_was_sent(messages: list) -> str:
    """The system prompt and the newest message (with any background in front)."""
    if not messages:
        return ""
    return f"{messages[0].content}\n\n--- newest message\n{messages[-1].content}"


async def _build(chat: ChatService, engine: MemoryEngine | None, sc: MemScenario) -> None:
    """Play the days in, memory catching up after every exchange. The earlier days are an
    earlier chat with the character; today is a new chat, so the model reads only today's
    messages word for word and everything before comes from memory (or nowhere)."""
    store = chat.store
    session = chat.refresh()
    now = utcnow()
    head = session.head_message_id
    for days_ago in sorted(sc.days, reverse=True):
        if days_ago == 0 and len(sc.days) > 1:
            session = chat.new_session(model=session.model, character_id=session.character_id)
            head = session.head_message_id
        when = now - timedelta(days=days_ago, minutes=30)
        day = (engine.today() if engine else now.date()) - timedelta(days=days_ago)
        for i, (user, reply) in enumerate(sc.days[days_ago]):
            at = to_iso(when + timedelta(minutes=2 * i))
            u = store.add_message(
                session.id, head, "user", user, created_at=at, day=day.isoformat()
            )
            a = store.add_message(session.id, u.id, "assistant", reply, created_at=at,
                                  day=day.isoformat())  # fmt: skip
            head = a.id
            if engine is not None:
                engine.after_reply(chat.refresh())
                await engine.run_all()
    chat.refresh()  # the chat goes on from the last message, with memory on or off


async def play(config: Config, sc: MemScenario, models_dir: Path, memory: bool,
               say: Callable[[str], None], ask: bool = True) -> tuple[list[Answer], dict]:  # fmt: skip
    out: list[Answer] = []
    graded: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "mem.db")
        registry = ProviderRegistry(config)
        engine = MemoryEngine(config, store, registry) if memory else None
        try:
            if engine is not None:
                await engine.start_semantic(models_dir)
            chat = ChatService(config, store, registry, engine)
            char = store.add_character("ai", Card.from_json(sc.card.to_json()))
            persona = store.add_character("user", PERSONA)
            store.kv_set("default_persona", str(persona.id))
            chat.new_session(model=config.models.chat, character_id=char.id)
            if sc.days:
                say(f"  building {sum(len(v) for v in sc.days.values())} exchanges of history…")
            await _build(chat, engine, sc)
            mems: list[str] = []
            if engine is not None:
                scope = engine.scope(chat.require_session())
                kept = engine.repo.list_memories(scope, 200)
                graded = grade_store(sc, kept) if sc.kept else {}
                mems = [
                    f"[{m.kind}{' ' + m.slot if m.slot else ''}{' pinned' if m.pinned else ''}"
                    f"{' replaced' if m.outdated else ''}] {m.content}"
                    for m in kept
                ]
            # One reply per question is a coin toss: each is asked TRIES times, with its own
            # seed (the same seeds in every run, so runs stay comparable).
            for p in sc.probes if ask else ():
                for seed in range(SEED, SEED + TRIES):
                    chat.set_param("seed", str(seed))
                    result = TurnResult()
                    t0 = time.perf_counter()
                    async for _ in chat.send(p.ask, result):
                        pass
                    secs = time.perf_counter() - t0
                    sent = "\n".join(m.content for m in chat.last_prompt())  # all the model got
                    passed = found(result.text, p.want) and not found(result.text, p.avoid)
                    out.append(Answer(sc.name, p.name, p.kind, p.ask, result.text, passed,
                                      found(sent, p.want), result.recalled, secs, mems,
                                      _what_was_sent(chat.last_prompt()), seed,
                                      len(chat.last_prompt()) - 2))  # fmt: skip
                    chat.undo()  # every question starts from the same history
        finally:
            await registry.aclose()
            store.close()
    return out, graded


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", normalize_for_search(text)))


def grade_store(sc: MemScenario, memories: list) -> dict:
    """What went into memory: the scenario's facts, and how clean the store is."""
    valid = [m for m in memories if not m.outdated]
    held = {}
    for k in sc.kept:
        has = any(all(found(m.content, (w,)) for w in k.words) for m in valid)
        ok = has if k.current else not has
        held[k.name] = held.get(k.name, True) and ok
    dupes = 0
    seen: list[set[str]] = []
    for m in valid:
        w = _words(m.content)
        if any(len(w & s) / max(1, len(w | s)) >= 0.6 for s in seen):
            dupes += 1
        seen.append(w)
    odd_tags = sum(1 for m in memories for x in (m.place, m.story_time) if x and len(x) > 40)
    return {
        "kept": held,
        "memories": len(valid),
        "keyed": sum(1 for m in valid if m.slot),
        "events": sum(1 for m in valid if m.kind == "event"),
        "duplicates": dupes,
        "odd_tags": odd_tags,
    }


KINDS = ("dated", "implicit", "updated", "detail", "no_past")
SEED = 7
TRIES = 8  # Ollama isn't exactly repeatable even with a seed: one reply per question is noise


def summary(rows: list[Answer]) -> dict[str, float]:
    s: dict[str, float] = {}
    for kind in KINDS:
        of_kind = [r for r in rows if r.kind == kind]
        s[kind] = sum(r.passed for r in of_kind) / len(of_kind) if of_kind else 0.0
    s["all"] = sum(r.passed for r in rows) / len(rows) if rows else 0.0
    s["seconds"] = sum(r.seconds for r in rows) / len(rows) if rows else 0.0
    return s


def _line(r: Answer) -> str:
    mark = "✓" if r.passed else "✗"
    why = (
        ""
        if r.passed or r.kind == "no_past"
        else ("  [sent, model missed]" if r.sent else "  [not sent]")
    )
    reply = r.reply.replace("\n", " ")[:90]
    return f"  {mark} {r.kind:<8} « {r.ask[:44]} » → {reply}…{why}"


async def run_memory_eval(
    config: Config, chat_model: str, models_dir: Path, out_file: Path,
    compare: Path | None = None, memory: bool = True, say: Callable[[str], None] = print,
    ask: bool = True,
) -> dict[str, float]:  # fmt: skip
    """``ask=False`` only builds the history and grades what memory kept (no replies)."""
    config = config.model_copy(deep=True)
    config.models.chat = chat_model
    config.generation.seed = SEED  # the same draws in every run: differences come from changes
    started = time.perf_counter()
    rows: list[Answer] = []
    stores: dict[str, dict] = {}
    for sc in SCENARIOS:
        say(f"\n▸ {sc.name} ({chat_model}, memory {'on' if memory else 'off'})")
        played, graded = await play(config, sc, models_dir, memory, say, ask)
        if graded:
            stores[sc.name] = graded
            facts = "  ".join(f"{'✓' if ok else '✗'} {n}" for n, ok in graded["kept"].items())
            say(f"  kept: {facts}")
            say("  store: " + ", ".join(f"{k} {v}" for k, v in graded.items() if k != "kept"))
        for r in played:
            say(_line(r))
        rows += played
    s = summary(rows)
    kept = [ok for g in stores.values() for ok in g["kept"].values()]
    if kept:
        s["kept"] = sum(kept) / len(kept)
    say(f"\nResult ({time.perf_counter() - started:.0f}s):")
    before = None
    if compare is not None and compare.is_file():
        old = json.loads(compare.read_text(encoding="utf-8"))
        before = old.get("summary")
        say(f"  compared with {compare.name} (memory {'on' if old.get('memory') else 'off'})")
    for key in (*KINDS, "all", "seconds", "kept"):
        if key not in s or (not rows and key != "kept"):
            continue
        v = s[key]
        shown = f"{v:.1f}s" if key == "seconds" else f"{v:.0%}"
        if before and key in before:
            d = v - before[key]
            shown += (
                f"  ({'+' if d >= 0 else ''}{d:.1f}s)"
                if key == "seconds"
                else f"  ({'+' if d >= 0 else ''}{d:.0%})"
            )
        say(f"  {key:<10} {shown}")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps({"chat": chat_model, "utility": config.models.utility, "memory": memory,
                    "summary": s, "stores": stores, "answers": [asdict(r) for r in rows]},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )  # fmt: skip
    say(f"Saved to {out_file}")
    return s
