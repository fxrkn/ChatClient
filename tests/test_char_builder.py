import base64
import json
import struct
import zlib

import pytest

from chatclient.char_builder import (
    WizardAnswers,
    build_card,
    clean_field,
    field_prompt,
    generate_field,
    options,
    parse_choice,
    read_card_file,
    safe_filename,
    write_card_file,
)
from chatclient.characters import Card, compile_system_prompt
from chatclient.providers.base import StreamEvent
from chatclient.providers.echo import EchoProvider


def test_parse_choice_numbers_custom_and_limits():
    opts = options("temperament")
    assert parse_choice("1", opts, 1) == [opts[0].phrase]
    assert parse_choice("1, 3", opts, 2) == [opts[0].phrase, opts[2].phrase]
    assert parse_choice("1 2 3", opts, 2) == [opts[0].phrase, opts[1].phrase]  # capped
    assert parse_choice("99", opts, 1) == []  # out of range ignored
    assert parse_choice("a bit wild", opts, 2) == ["a bit wild"]  # own words
    assert parse_choice("", opts, 2) == []


def test_build_card_reads_naturally():
    a = WizardAnswers(
        name="Theo",
        concept="a fisherman from the coast, 40",
        temperament=["calm and unhurried", "grumpy but kind-hearted"],
        speech=["speaks in short, dry sentences; no wasted words"],
        values=["freedom"],
        fear=["being alone"],
        relationship=["they are meeting for the first time"],
        genre=["in the present day, in everyday life"],
        place="on the pier at dawn",
        example="Theo is grumpy today.",
    )
    card = build_card(a)
    assert card.description.startswith("{{char}}: a fisherman from the coast, 40.")
    assert "The story is set in the present day" in card.description
    assert "Temperament: calm and unhurried; grumpy but kind-hearted." in card.personality
    assert "Deepest fear: being alone." in card.personality
    assert card.scenario == (
        "{{char}} and {{user}}: they are meeting for the first time. Scene: on the pier at dawn."
    )
    assert card.mes_example == "<START>\n{{char}}: Theo is grumpy today."
    text = compile_system_prompt(card, None)
    assert "Theo: a fisherman" in text and "{{" not in text


def test_build_card_minimal_answers():
    card = build_card(WizardAnswers(name="X"))
    assert card.name == "X" and card.description == "" and card.personality == ""


def test_clean_mes_example_normalises_markers():
    assert clean_field("mes_example", "< start >\n{{user}}: hi").startswith("<START>\n")
    assert (
        clean_field("mes_example", "{{user}}: hi\n{{char}}: yo")
        == "<START>\n{{user}}: hi\n{{char}}: yo"
    )
    assert clean_field("first_mes", '  "Hello there."  ') == "Hello there."


def test_field_prompt_is_small_and_in_english():
    card = Card(name="Alpha", description="An innkeeper.", personality="Gentle.")
    msgs = field_prompt(card, "first_mes")
    assert "Write in English" in msgs[0].content
    assert "Name: Alpha" in msgs[1].content and "Task:" in msgs[1].content
    assert sum(len(m.content) for m in msgs) < 2000  # fits easily in a small model


async def test_generate_field_strips_thinking(monkeypatch):
    async def fake(self, model, messages, params):
        for piece in ["<think>hmm</think>", '"*The door opens.* ', 'Welcome."']:
            yield StreamEvent(text=piece)

    monkeypatch.setattr(EchoProvider, "stream_chat", fake)
    from chatclient.config import ProviderConfig

    p = EchoProvider("echo", ProviderConfig(type="echo"))
    text = await generate_field(p, "echo", Card(name="E"), "first_mes")
    assert text == "*The door opens.* Welcome."


# ── import / export ──────────────────────────────────────────────────────────


def _chunk(ctype: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + ctype + body + struct.pack(">I", zlib.crc32(ctype + body))


def _png(*chunks: bytes) -> bytes:
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    return b"\x89PNG\r\n\x1a\n" + ihdr + b"".join(chunks) + _chunk(b"IEND", b"")


def test_import_png_v2_text_chunk(tmp_path):
    card = {"spec": "chara_card_v2", "data": {"name": "Zoë", "first_mes": "Hello!"}}
    encoded = base64.b64encode(json.dumps(card, ensure_ascii=False).encode()).decode()
    path = tmp_path / "zoe.png"
    path.write_bytes(_png(_chunk(b"tEXt", b"chara\x00" + encoded.encode("latin-1"))))
    c = read_card_file(path)
    assert c.name == "Zoë" and c.first_mes == "Hello!"


def test_import_png_prefers_ccv3_and_reads_itxt(tmp_path):
    v2 = base64.b64encode(json.dumps({"data": {"name": "Old"}}).encode())
    v3 = base64.b64encode(json.dumps({"spec": "chara_card_v3", "data": {"name": "New"}}).encode())
    itxt = b"ccv3\x00" + b"\x01\x00" + b"\x00" + b"\x00" + zlib.compress(v3)
    path = tmp_path / "c.png"
    path.write_bytes(_png(_chunk(b"tEXt", b"chara\x00" + v2), _chunk(b"iTXt", itxt)))
    assert read_card_file(path).name == "New"


def test_import_rejects_png_without_card(tmp_path):
    path = tmp_path / "plain.png"
    path.write_bytes(_png())
    with pytest.raises(ValueError, match="no embedded"):
        read_card_file(path)


def test_json_export_import_roundtrip(tmp_path):
    card = Card(name="Gamma", description="Mechanic.", tags=["sci-fi"], extra={"creator": "me"})
    path = write_card_file(card, tmp_path / "out" / f"{safe_filename('Gamma / v2')}.json")
    assert path.name == "Gamma__v2.json"
    back = read_card_file(path)
    assert (back.name, back.description, back.tags) == ("Gamma", "Mechanic.", ["sci-fi"])
    assert back.extra["creator"] == "me"


def test_import_json_with_bom(tmp_path):
    path = tmp_path / "bom.json"
    path.write_bytes("﻿".encode() + json.dumps({"name": "Bom"}).encode())
    assert read_card_file(path).name == "Bom"


def test_mature_card_states_age_and_content():
    from chatclient.characters import card_content

    a = WizardAnswers(
        name="Kai",
        content="mature",
        age="31",
        gender=["man"],
        concept="runs a cocktail bar",
        appearance="tall, dark stubble",
        likes="jazz; hates small talk",
        backstory="divorced two years ago",
        relationship=["old friends who go back years"],
        history="they kissed once, last summer",
        themes=["romance and passion", "explicit, detailed sex"],
    )
    card = build_card(a)
    assert card.description.startswith(
        "{{char}} is a 31-year-old man. {{char}}: runs a cocktail bar."
    )
    assert "Appearance: tall, dark stubble." in card.description
    assert "Background: divorced two years ago." in card.description
    assert "Likes and dislikes: jazz; hates small talk." in card.personality
    assert "old friends who go back years. they kissed once, last summer." in card.scenario
    assert "both are adults" in card.scenario and "Themes the story explores" in card.scenario
    assert card_content(card) == "mature" and "mature" in card.tags
    assert card_content(Card.from_json(card.to_json())) == "mature"  # survives export/import


def test_identity_line_variants():
    assert build_card(WizardAnswers(name="X", age="18", gender=["woman"])).description == (
        "{{char}} is an 18-year-old woman."
    )
    assert build_card(WizardAnswers(name="X", age="late twenties")).description == (
        "{{char}}: late twenties."
    )
    assert build_card(WizardAnswers(name="X", age="28")).description == (
        "{{char}} is a 28-year-old person."
    )


def test_age_rules():
    from chatclient.char_builder import age_ok, parse_age

    assert parse_age("28 years old") == 28 and parse_age("about thirty") is None
    assert age_ok("", "standard") and age_ok("young", "standard")
    assert age_ok("28", "mature") and not age_ok("16", "mature") and not age_ok("", "mature")


def test_mature_card_sets_the_tone_of_ai_fields():
    from chatclient.characters import set_card_content

    card = Card(name="X", description="d")
    assert "adult (18+)" not in field_prompt(card, "first_mes")[0].content
    set_card_content(card, "mature")
    assert "adult (18+)" in field_prompt(card, "first_mes")[0].content
