"""Configuration: TOML file validated with Pydantic.

Layering (lowest to highest priority): built-in defaults → config.toml →
provider settings → per-session overrides (stored in the database, set via /set).
"""

from __future__ import annotations

import logging
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from chatclient.theme import COLOR_KEYS, DEFAULT_THEME, PRESETS, valid_color

log = logging.getLogger(__name__)

KEYRING_SERVICE = "chatclient"

DEFAULT_SYSTEM_PROMPT = (
    "You are a warm, thoughtful conversation partner and a skilled storyteller. "
    "Always reply in the same language the user writes in, unless they ask otherwise. "
    "Stay consistent with everything established earlier in the conversation: names, "
    "places, events, relationships and the user's preferences. "
    "Write naturally; avoid needless disclaimers."
)

ProviderType = Literal["openai_compat", "ollama", "anthropic", "gemini", "echo"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProviderConfig(_Strict):
    type: ProviderType
    base_url: str | None = None
    # API key sources, checked in this order: env var → OS keychain → literal (discouraged)
    api_key_env: str | None = None
    api_key: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    timeout: float = 120.0
    context_tokens: int | None = None  # overrides [context].max_tokens for this provider
    # Reply-length cap when the session doesn't set one. Cloud services reserve credit
    # for the cap, so sending none (= the model's maximum) can fail on small balances.
    max_tokens: int | None = None
    # openai_compat
    stream_usage: bool = True
    # ollama
    num_ctx: int | None = None
    keep_alive: str | None = "30m"
    # Reasoning ("thinking") for models that support it. Off by default: in chat and
    # roleplay it mostly adds a long silent pause before every reply.
    think: bool | None = False
    # anthropic
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    refusal_fallback: bool = True


class GenerationConfig(_Strict):
    # All unset by default: the model's own settings apply (Ollama models carry the
    # values their makers recommend).
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    max_tokens: int | None = None  # None = provider default
    repetition_penalty: float | None = None
    seed: int | None = None
    stop: list[str] | None = None


class ContextConfig(_Strict):
    max_tokens: int = 8192  # prompt budget (system prompt + history)


class ModelsConfig(_Strict):
    chat: str = ""  # "provider:model"; empty = last used, else auto-detect
    utility: str = ""  # story summaries, picture prompts; empty = the chat model
    # Memory's two models. Empty = that part doesn't run (never another model by itself).
    selector: str = ""  # picks from the notes that no longer fit in the prompt; small, fast
    extractor: str = ""  # turns the conversation into notes; what it gets wrong stays
    # if a free OpenRouter model is busy, switch to another one. Off by default: another
    # model mid-chat changes the character's voice without the user choosing it
    free_fallback: bool = False


class UIConfig(_Strict):
    theme: str = DEFAULT_THEME  # soft | warm | nord | rose | light | classic
    colors: dict[str, str] = Field(default_factory=dict)  # per-colour overrides of the theme
    clear_on_start: bool = True
    max_width: int = 90  # reading width for replies; long lines are tiring to read
    style_actions: bool = True  # show *actions* in italics without the asterisks
    style_speech: bool = True  # "quoted speech" in a slightly brighter colour
    character_colors: bool = True  # each character's name in its own colour
    typing_indicator: bool = True  # "<name> is typing… 2.1s" while waiting for a reply
    # inline: one column, like a normal terminal; panel: full screen, the chat on the left
    # and the character (picture, personality, memories) on the right (/layout)
    layout: Literal["inline", "panel"] = "inline"
    panel_width: int = Field(default=34, ge=20, le=80)  # columns of the side panel

    @field_validator("theme")
    @classmethod
    def _check_theme(cls, v: str) -> str:
        if v not in PRESETS:
            raise ValueError(f"unknown theme {v!r} (available: {', '.join(PRESETS)})")
        return v

    @field_validator("colors")
    @classmethod
    def _check_colors(cls, v: dict[str, str]) -> dict[str, str]:
        for key, value in v.items():
            if key not in COLOR_KEYS:
                raise ValueError(f"unknown colour {key!r} (known: {', '.join(COLOR_KEYS)})")
            if not valid_color(value):
                raise ValueError(f"{key} = {value!r}: use '#rrggbb' or 'default'")
        return v

    @field_validator("max_width")
    @classmethod
    def _check_width(cls, v: int) -> int:
        if v < 30:
            raise ValueError("max_width must be at least 30")
        return v


class MemoryConfig(_Strict):
    timezone: str = "auto"  # "auto" = system timezone, or an IANA name like "Europe/Istanbul"
    enabled: bool = True  # long-term memory: notes and the story so far
    # Each chat is its own story with its own notes. "character" (notes shared by all chats
    # with a character) is only for --eval-memory; in config.toml it is ignored.
    scope: Literal["character", "session"] = "session"
    wait: float = Field(default=2.0, ge=0, le=60)  # seconds a reply waits for the selector
    write_after_tokens: int = Field(default=1500, ge=200)  # new text before notes are made
    embeddings: str = "auto"  # semantic search: auto | off | fastembed[:model] | ollama:<model>
    keep_recent_messages: int = Field(default=12, ge=2)  # never summarised away
    summarize_after_tokens: int = Field(default=1500, ge=200)  # older text before a summary
    summary_tokens: int = Field(default=900, ge=0)  # budget for the "story so far"


class RoleplayConfig(_Strict):
    rules: str | None = None  # replaces the built-in narration rules for character chats
    stop_at_user_turn: bool = True  # stop generating when the model starts writing as you
    content: Literal["standard", "mature"] = "standard"  # mature: adult fiction, no lectures


class ImagesConfig(_Strict):
    """Pictures of the scene (see /pic; /pic setup asks for all of this)."""

    backend: Literal["comfyui", "cloud"] = "comfyui"  # local ComfyUI, or an online model
    cloud_model: str = ""  # cloud: "provider:model", an image model (e.g. on OpenRouter)
    url: str = "http://127.0.0.1:8188"
    style: Literal["tags", "natural"] = "tags"  # tags: SD 1.5 / SDXL / Pony; natural: Flux
    quality: str = "masterpiece, best quality"  # put in front of every prompt ("" for none)
    extra: str = ""  # added to every picture, as written (a style, LoRA trigger words…)
    negative: str = ""  # added to the workflow's negative prompt
    inline: Literal["auto", "sixel", "off"] = "auto"  # draw pictures inside the terminal
    inline_width: int = 384  # pixels
    open: bool = False  # also open each picture in the image viewer (always, if not inline)
    timeout: float = 180.0  # seconds to wait for ComfyUI


class Config(_Strict):
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    images: ImagesConfig = Field(default_factory=ImagesConfig)
    roleplay: RoleplayConfig = Field(default_factory=RoleplayConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)

    @field_validator("providers")
    @classmethod
    def _check_names(cls, v: dict[str, ProviderConfig]) -> dict[str, ProviderConfig]:
        for name in v:
            if ":" in name or not name.strip():
                raise ValueError(f"invalid provider name {name!r} (no ':' allowed)")
            if name == "echo":
                raise ValueError("'echo' is a reserved built-in provider name")
        return v


class ConfigError(Exception):
    pass


DEFAULT_CONFIG_TOML = '''\
# ChatClient configuration
# Models are addressed as "provider:model", e.g. "ollama:llama3.1:8b" or "anthropic:claude-opus-5-5".
# A built-in "echo" provider (model "echo:echo") is always available for offline testing.

# system_prompt = """..."""   # uncomment to replace the default system prompt

[ui]
theme = "soft"           # soft | warm | nord | rose | light | classic  (try them live with /theme)
clear_on_start = true    # start with a clean screen
max_width = 90           # reading width of replies (characters)
style_actions = true     # *actions* shown in italics, without the asterisks
style_speech = true      # "quoted speech" a touch brighter than narration
character_colors = true  # each character's name in its own colour (/char color to pick one)
typing_indicator = true  # "<name> is typing… 2.1s" while waiting
# The font itself is set in your terminal app (Windows Terminal → Settings → Profile →
# Appearance). Colours can be fine-tuned here, as "#rrggbb" or "default":
# [ui.colors]
# text = "#d6d3d1"       # reply text
# accent = "#93c5fd"     # character name, prompt arrow
# user = "#a7c4a0"       # your name
# action = "#a8a29e"     # *actions*
# speech = "#f0e6d6"     # "quoted speech"
# dim = "#78716c"        # info lines and stats
# bar_bg = "#262626"     # bottom bar background
# bar_fg = "#a8a29e"     # bottom bar text

[models]
chat = ""                # empty = last used model, otherwise auto-detect a local server
utility = ""             # story summaries, picture prompts; empty = the chat model
selector = ""            # memory: only for very many notes, picks from those that don't fit
extractor = ""           # memory: makes notes from the chat. Pick a good one: its mistakes stay
                         # (both can be set in the app: /memory selector, /memory extractor)
free_fallback = false    # true: a busy free OpenRouter model is swapped for a working one (see /free)

[generation]             # unset = the model's own settings; override per session with /set
# temperature = 0.8
# top_p = 0.95
# top_k = 40
# min_p = 0.05
# max_tokens = 1024      # unset = provider default
# repetition_penalty = 1.1
# seed = 42

[context]
max_tokens = 8192        # prompt budget for system prompt + history

[roleplay]               # character chats
stop_at_user_turn = true # cut the reply if the model starts writing your lines
content = "standard"     # "mature": adult fiction, no lectures or disclaimers (see /content)
# rules = """..."""      # replace the built-in narration rules

[images]                 # pictures of the scene (/pic setup walks through these)
backend = "comfyui"      # "comfyui" (local) or "cloud" (an image model online)
cloud_model = ""         # cloud: provider:model, e.g. an image model on OpenRouter
url = "http://127.0.0.1:8188"
style = "tags"           # "tags" for SD 1.5 / SDXL / Pony checkpoints, "natural" for Flux
quality = "masterpiece, best quality"
extra = ""               # added to every picture as written (style, LoRA trigger words…)
negative = ""            # added to the workflow's negative prompt
inline = "auto"          # show pictures in the terminal (Sixel): "auto", "sixel" (force) or "off"
open = false             # also open them in the image viewer (always done when not inline)

[memory]
enabled = true           # long-term memory: notes and the story so far
wait = 2                 # seconds a reply waits for the selector; 0 = never (its pick then helps
                         # the next reply)
write_after_tokens = 1500  # make notes after this much new text (and when you leave the chat)
embeddings = "auto"      # finding notes by meaning: auto (local model, ~0.2 GB once) | off
summary_tokens = 900     # space for the "story so far"
timezone = "auto"        # or e.g. "Europe/Istanbul"

# ── Local providers ──────────────────────────────────────────────────────────
[providers.ollama]
type = "ollama"
base_url = "http://localhost:11434"
num_ctx = 8192           # Ollama's own default is small; keep >= [context].max_tokens
keep_alive = "30m"
think = false            # reasoning models (Qwen3, DeepSeek-R1…): false = much faster replies

[providers.lmstudio]
type = "openai_compat"
base_url = "http://localhost:1234/v1"

[providers.llamacpp]
type = "openai_compat"
base_url = "http://localhost:8080/v1"

# ── Cloud providers (keys: env var, or `chatclient --set-key NAME` for the OS keychain) ──
[providers.openai]
type = "openai_compat"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
context_tokens = 32000

[providers.openrouter]
type = "openai_compat"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"
context_tokens = 32000

[providers.anthropic]
type = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
context_tokens = 32000
effort = "low"           # low = fastest replies; raise to medium/high for richer writing
refusal_fallback = true  # retry declined requests on a fallback model (newest Claude models)

[providers.gemini]
type = "gemini"
api_key_env = "GEMINI_API_KEY"
context_tokens = 32000

# [providers.groq]
# type = "openai_compat"
# base_url = "https://api.groq.com/openai/v1"
# api_key_env = "GROQ_API_KEY"
'''


# Settings that existed once and were removed: still accepted in older config files
# (ignored), so updating ChatClient never stops it from starting.
RETIRED_KEYS = {
    "memory": (
        "brief",
        "brief_timeout",
        "day_boundary",
        "every_exchanges",
        "recall_tokens",
        "scope",
    ),
    "roleplay": ("rewrite_repeats", "reminder"),
    "ui": ("language", "show_stats"),
    "models": ("refusal_fallback",),
}

# Settings that got another name: the old one still works in older config files.
RENAMED_KEYS = {"models": {"writer": "extractor"}}


def _rename_old(data: dict) -> None:
    for section, names in RENAMED_KEYS.items():
        table = data.get(section)
        if isinstance(table, dict):
            for old, new in names.items():
                if old in table:
                    value = table.pop(old)
                    table.setdefault(new, value)


def _drop_retired(data: dict) -> None:
    for section, keys in RETIRED_KEYS.items():
        table = data.get(section)
        if isinstance(table, dict):
            for key in keys:
                if table.pop(key, None) is not None:
                    log.info("config: [%s] %s is no longer used; ignored", section, key)


def load_config(path: Path, *, create: bool = True) -> Config:
    """Load config from ``path``; write the commented default template if missing."""
    if not path.exists():
        if not create:
            return Config()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
        log.info("wrote default config to %s", path)
    try:
        # utf-8-sig: Windows editors (Notepad, PowerShell) often prepend a BOM.
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    _drop_retired(data)
    _rename_old(data)
    try:
        return Config.model_validate(data)
    except ValidationError as e:
        lines = [f"{path}: invalid configuration"]
        for err in e.errors():
            loc = ".".join(str(p) for p in err["loc"])
            lines.append(f"  {loc}: {err['msg']}")
        raise ConfigError("\n".join(lines)) from e
