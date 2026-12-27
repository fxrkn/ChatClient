"""Measure the selector: ``chatclient --eval-selector --selector provider:model``.

Invented notes and messages; for each message it is known which notes a reply needs, or
that it needs none. The real prompt goes to the real model and code compares the
numbers: no judge. Three things count:

- recalled: a needed note was picked;
- quiet: nothing was picked where nothing is needed (a shared topic is the hard case:
  some other book is not Oskar's book);
- seconds: half of the answers within the median, nine in ten within p90. A reply waits
  for this.

(The notes and messages below are test data; the app itself never sees them.)
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from chatclient.config import Config
from chatclient.memory import selector
from chatclient.memory.tasks import complete_full
from chatclient.providers.base import ProviderError
from chatclient.providers.registry import ProviderRegistry, parse_model_ref

CHAR, USER = "Nora", "Theo"

# What counts as good enough (see docs/DOCUMENTATION.md)
WANT_RECALLED, WANT_QUIET, WANT_P90 = 0.85, 0.90, 2.0

NOTES = [
    "Oskar owns a thick white hardcover book with a torn corner.",  # 1
    "Oskar lent his white hardcover book to Theo until the end of the month.",  # 2
    "Theo's cat is called Biscuit.",  # 3
    "Theo works nights as a baker.",  # 4
    "Theo moved from Hull to Lisbon in October.",  # 5
    "Theo is allergic to shellfish.",  # 6
    "Theo's sister Ingrid is getting married on 14 June.",  # 7
    "Nora promised to teach Theo to swim before the summer.",  # 8
    "Theo is afraid of dogs since one bit him as a child.",  # 9
    "Ingrid and her father haven't spoken for three years.",  # 10
    "Theo hid the spare key under the blue flowerpot.",  # 11
    "Nora and Theo had their first kiss on the ferry.",  # 12
    "Theo drinks his coffee black.",  # 13
    "Theo is learning to play the cello.",  # 14
    "Nora's grandfather built the clock in the hallway.",  # 15
    "Theo stopped drinking alcohol in March.",  # 16
]


@dataclass(frozen=True)
class Case:
    kind: str
    message: str
    need: tuple[int, ...] = ()  # any one of these is enough; empty: nothing is needed
    before: str = ""  # what the character said just before


CASES = [
    Case("named", "Have you seen Oskar's book anywhere?", (1, 2)),
    Case("named", "biscuit threw up on the carpet again", (3,)),
    Case("named", "Ingrid called me this morning.", (7, 10)),
    Case("described", "That thick white one with the torn corner, where did we put it?", (1, 2)),
    Case("described", "My sister wants to know if you're coming in June.", (7,)),
    Case("described", "What's that ticking thing in the hallway worth, do you think?", (15,)),
    Case("described", "Remember that night on the ferry?", (12,)),
    Case("pointing back", "Did I ever give it back to him?", (1, 2), "Oskar was here earlier."),
    Case("pointing back", "And will he come to it, their father?", (7, 10),
         "Ingrid's wedding is going to be beautiful."),
    Case("implied", "*locked out, pats his empty pockets* Great. Just great.", (11,)),
    Case("implied", "Let's order the prawn risotto for both of us!", (6,)),
    Case("implied", "*a huge hound comes running towards us, off its leash*", (9,)),
    Case("implied", "Pour me a glass of that red, will you?", (16,)),
    Case("implied", "The lake is warm enough now. You haven't forgotten, have you?", (8,)),
    Case("implied", "I'm exhausted, I only got to bed at eight this morning.", (4,)),
    Case("asked", "Which city do I live in now?", (5,)),
    Case("asked", "Quick, how do I take my coffee?", (13,)),
    Case("asked", "Guess which instrument kept my neighbours awake last night.", (14,)),
    Case("same topic", "I finished a great novel on the train yesterday."),
    Case("same topic", "Marta's book is so thin you could read it in an hour."),
    Case("same topic", "Can you recommend me something to read?"),
    Case("same topic", "My neighbour's cat had kittens."),
    Case("same topic", "They're building a new train station in Oslo."),
    Case("same topic", "A colleague of yours got married, I heard?"),
    Case("same topic", "Do you like the violin?"),
    Case("small talk", "Good morning! Slept well?"),
    Case("small talk", "*smiles and shrugs* If you say so."),
    Case("small talk", "Okay, go on."),
    Case("small talk", "Haha, you're impossible."),
    Case("small talk", "*sits down next to you and looks out of the window*"),
    Case("small talk", "It's getting cold in here."),
    Case("small talk", "Shall we watch a film tonight?"),
    Case("unrelated", "How do I sort a list in Python?"),
    Case("unrelated", "What's the capital of Australia?"),
    Case("moved on", "Anyway. What are you cooking?", (), "Oskar's book is on the shelf, I think."),
    Case("moved on", "Never mind that. Look at that sunset!", (), "Biscuit is asleep on your coat."),
]  # fmt: skip


@dataclass
class Row:
    kind: str
    message: str
    need: list[int]
    picked: list[int]
    ok: bool
    seconds: float
    tokens: int
    error: str = ""


def judge(case: Case, picked: list[int]) -> bool:
    return bool(set(picked) & set(case.need)) if case.need else not picked


async def run_selector_eval(
    config: Config, out_file: Path, say: Callable[[str], None] = print
) -> bool:
    ref = parse_model_ref(config.models.selector)
    registry = ProviderRegistry(config)
    rows: list[Row] = []
    say(f"▸ {ref}: {len(CASES)} messages, {len(NOTES)} notes")
    try:
        provider = registry.get(ref.provider)
        ask = selector.prompt(CHAR, USER, NOTES, [], "Hello.")
        await complete_full(  # a local model is loaded now, not during the first question
            provider, ref.model, ask, max_tokens=selector.MAX_TOKENS, schema=selector.SCHEMA
        )
        for case in CASES:
            earlier = [(USER, "Hey."), (CHAR, case.before or "There you are.")]
            ask = selector.prompt(CHAR, USER, NOTES, earlier, case.message)
            picked: list[int] = []
            tokens, error = 0, ""
            t0 = time.perf_counter()
            try:
                done = await complete_full(
                    provider, ref.model, ask,
                    max_tokens=selector.MAX_TOKENS, schema=selector.SCHEMA,
                )  # fmt: skip
                tokens = (done.usage.prompt_tokens or 0) + (done.usage.completion_tokens or 0)
                picked = selector.parse(done.text, len(NOTES))
            except (ProviderError, ValueError) as e:
                error = str(e).split("\n")[0]
            secs = time.perf_counter() - t0
            ok = not error and judge(case, picked)
            rows.append(
                Row(case.kind, case.message, list(case.need), picked, ok, secs, tokens, error)
            )
            if not ok:
                said = (
                    error or f"picked {picked or 'nothing'}, needed {list(case.need) or 'nothing'}"
                )
                say(f"  ✗ {case.kind:<14} « {case.message[:52]} » {said}")
    finally:
        await registry.aclose()
    s = summary(rows)
    say(
        f"recalled {s['recalled']:.0%} (want {WANT_RECALLED:.0%}) · quiet {s['quiet']:.0%} "
        f"(want {WANT_QUIET:.0%}) · median {s['median']:.2f}s · p90 {s['p90']:.2f}s "
        f"(want {WANT_P90:.0f}s) · {s['tokens']:.0f} tokens in all"
    )
    good = s["recalled"] >= WANT_RECALLED and s["quiet"] >= WANT_QUIET and s["p90"] <= WANT_P90
    say("good enough" if good else "not good enough")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps({"selector": str(ref), "summary": s, "rows": [asdict(r) for r in rows]},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )  # fmt: skip
    say(f"Saved to {out_file}")
    return good


def summary(rows: list[Row]) -> dict[str, float]:
    needed = [r.ok for r in rows if r.need]
    silent = [r.ok for r in rows if not r.need]
    secs = sorted(r.seconds for r in rows)
    return {
        "recalled": sum(needed) / len(needed),
        "quiet": sum(silent) / len(silent),
        "median": secs[len(secs) // 2],
        "p90": secs[int(len(secs) * 0.9)],
        "tokens": float(sum(r.tokens for r in rows)),
    }
