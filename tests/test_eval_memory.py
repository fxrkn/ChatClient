"""--eval-memory runs end to end (with the offline echo model) and checks by code."""

import json

from chatclient.config import Config, MemoryConfig
from chatclient.evaluate_memory import (
    NOT_REMEMBERING,
    SCENARIOS,
    TRIES,
    found,
    run_memory_eval,
)


def test_found_matches_whole_words_only():
    assert found("You moved to Bristol!", ("bristol",))
    assert found("It's on March 3rd.", ("march 3rd",))
    assert not found("Have a good night tonight", ("nigh",))
    assert found("I don’t remember that.", NOT_REMEMBERING)  # curly apostrophe too


def test_every_probe_has_expected_words_the_question_does_not_give_away():
    for sc in SCENARIOS:
        for p in sc.probes:
            if p.kind != "no_past":
                assert not found(p.ask, p.want), p.name  # else "sent" would always be true


async def test_the_eval_plays_every_probe_from_the_same_history(tmp_path):
    config = Config(memory=MemoryConfig(embeddings="off"))
    out = tmp_path / "memory.json"
    lines: list[str] = []
    s = await run_memory_eval(config, "echo:echo", tmp_path / "models", out, memory=False,
                              say=lines.append)  # fmt: skip
    data = json.loads(out.read_text(encoding="utf-8"))
    answers = data["answers"]
    assert len(answers) == TRIES * sum(len(sc.probes) for sc in SCENARIOS)
    # echo repeats the question back: the visible history never holds the early days
    early = [a for a in answers if a["probe"] in ("trip", "birthday", "city")]
    assert early and not any(a["sent"] for a in early)
    assert data["memory"] is False and 0.0 <= s["all"] <= 1.0
    assert any("Result" in line for line in lines)


def test_the_store_grade_checks_facts_kept_and_facts_replaced():
    from types import SimpleNamespace

    from chatclient.evaluate_memory import grade_store

    def mem(text, outdated=False, slot=None):
        return SimpleNamespace(content=text, outdated=outdated, slot=slot, kind="fact",
                               place=None, story_time=None)  # fmt: skip

    sc = SCENARIOS[0]
    g = grade_store(sc, [
        mem("Sam's cat is called Snow."), mem("Sam is currently in Leeds.", outdated=True),
        mem("Sam lives in Bristol.", slot="sam city"), mem("Sam lives in Bristol now."),
    ])  # fmt: skip
    assert g["kept"]["cat"] and g["kept"]["city"] and g["kept"]["old city"]
    assert not g["kept"]["job"]
    assert g["keyed"] == 1 and g["duplicates"] == 1
    g = grade_store(sc, [mem("Sam is currently in Leeds.")])
    assert not g["kept"]["old city"]
