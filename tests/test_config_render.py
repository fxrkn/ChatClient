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


def test_help_and_unknown_keys():
    text = help_text(Translator())
    assert text.startswith("Commands") and "/continue" in text and "Ctrl+P" in text
    assert "/lang" not in text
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
