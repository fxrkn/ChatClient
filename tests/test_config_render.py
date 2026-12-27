import io
import re

import pytest

from chatclient.config import DEFAULT_CONFIG_TOML, ConfigError, load_config
from chatclient.i18n import Translator, help_text
from chatclient.ui.render import StreamWriter


def test_default_template_is_valid(tmp_path):
    path = tmp_path / "config.toml"
    cfg = load_config(path)  # writes the template
    assert path.read_text(encoding="utf-8") == DEFAULT_CONFIG_TOML
    assert {"ollama", "lmstudio", "openrouter", "anthropic", "gemini"} <= set(cfg.providers)


def test_typos_are_reported(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[ui]\nthem = "soft"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="them"):
        load_config(path)


def test_config_with_utf8_bom(tmp_path):
    path = tmp_path / "config.toml"
    path.write_bytes('﻿[ui]\ntheme = "warm"\n'.encode())
    assert load_config(path).ui.theme == "warm"


def test_the_retired_language_setting_is_ignored(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[ui]\nlanguage = "tr"\n', encoding="utf-8")
    assert load_config(path).ui.theme  # loads; the old key is dropped


def test_notes_are_per_chat_even_with_an_older_config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[memory]\nscope = "character"\n', encoding="utf-8")
    assert load_config(path).memory.scope == "session"


def test_the_old_name_of_the_extractor_still_works(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[models]\nwriter = "cloud:good"\n', encoding="utf-8")
    assert load_config(path).models.extractor == "cloud:good"


def test_help_and_unknown_keys():
    text = help_text(Translator())
    assert text.startswith("Commands") and "/continue" in text and "Ctrl+P" in text
    assert "/lang" not in text
    assert "/providers" not in text and "/help all" in text  # the short list
    assert text.count("\n  /") <= 15
    every = help_text(Translator(), "all")
    assert "/providers" in every and "/switch" not in every and "/sessions" not in every
    pic = help_text(Translator(), "pic")
    assert "/pic lora" in pic and "/chats" not in pic
    assert "/help all" in help_text(Translator(), "nonsense")
    assert Translator()("missing-key") == "missing-key"


def test_stream_writer_wraps_on_word_boundaries():
    buf = io.StringIO()
    w = StreamWriter(buf, width=21, margin=1)  # 20 usable columns
    for chunk in ["Once upon a time in", " a faraway kingdom li", "ved a dragon"]:
        w.write(chunk)
    w.finish()
    lines = re.sub(r"\x1b\[[0-9;]*m", "", buf.getvalue()).split("\n")  # count visible chars
    assert all(len(line) <= 20 for line in lines)
    assert " ".join(lines).split() == [
        "Once",
        "upon",
        "a",
        "time",
        "in",
        "a",
        "faraway",
        "kingdom",
        "lived",
        "a",
        "dragon",
    ]
