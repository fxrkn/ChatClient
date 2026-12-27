"""Entry point: argument parsing, wiring, and the interactive or one-shot run."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import getpass
import logging
import os
import sys
import tomllib
import warnings
from logging.handlers import RotatingFileHandler
from pathlib import Path

from chatclient import __version__, selfupdate
from chatclient.config import DEFAULT_CONFIG_TOML, Config, ConfigError, load_config
from chatclient.core.chat import ChatError, ChatService, TurnResult
from chatclient.i18n import Translator
from chatclient.keys import SOURCE_KEYCHAIN, KeyStore
from chatclient.library import Library
from chatclient.memory.engine import MODEL_KEY, OFF, MemoryEngine
from chatclient.paths import AppPaths, resolve_paths
from chatclient.providers.base import ProviderError
from chatclient.providers.registry import ProviderRegistry, verify_key
from chatclient.storage import Store
from chatclient.timeutil import resolve_tz


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="chatclient",
        description="Terminal AI chat for conversation, storytelling and roleplay.",
    )
    p.add_argument("--version", action="version", version=f"chatclient {__version__}")
    p.add_argument("-m", "--model", help="model to use, as provider:model")
    p.add_argument("-s", "--session", type=int, help="open session by id")
    p.add_argument("-n", "--new", action="store_true", help="start a new session")
    p.add_argument("-c", "--char", help="start a new session with this character (name or id)")
    p.add_argument("-p", "--prompt", help="send one message, print the reply, and exit")
    p.add_argument("--home", help="keep config and data in this directory")
    p.add_argument("--set-key", metavar="PROVIDER", help="store an API key in the OS keychain")
    p.add_argument("--update", action="store_true", help="install the newest version")
    p.add_argument(
        "--uninstall", action="store_true", help="remove ChatClient (asks about your data)"
    )
    p.add_argument("--debug", action="store_true", help="verbose logging to the log file")
    p.add_argument(
        "--eval-roleplay",
        action="store_true",
        help="play scripted chats with a real model and score the replies (uses -m and --judge)",
    )
    p.add_argument(
        "--eval-memory",
        action="store_true",
        help="play a few days of chat, then check what the character remembers (uses -m)",
    )
    p.add_argument(
        "--eval-selector",
        action="store_true",
        help="check which notes the selector model picks for invented messages (uses --selector)",
    )
    p.add_argument("--judge", help="model that grades --eval-roleplay replies (provider:model)")
    p.add_argument(
        "--utility",
        help="model for summaries in the evals (provider:model, or 'chat' for -m)",
    )
    p.add_argument("--selector", help="memory's selector model in the evals (provider:model)")
    p.add_argument("--extractor", help="memory's extractor model in the evals (provider:model)")
    p.add_argument("--compare", help="an earlier eval result file to compare with")
    p.add_argument("--no-memory", action="store_true", help="run an eval without memory")
    p.add_argument(
        "--kept-only",
        action="store_true",
        help="--eval-memory: only check what went into memory, ask no questions",
    )
    p.add_argument("--regrade", help="grade an earlier --eval-roleplay result again (--judge)")
    p.add_argument(
        "--serve",
        action="store_true",
        help="run headless for another front end: JSON lines on stdin/stdout (docs/PROTOCOL.md)",
    )
    return p.parse_args(argv)


def setup_logging(paths: AppPaths, debug: bool) -> None:
    handler = RotatingFileHandler(
        paths.log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    for noisy in ("httpx", "httpcore", "httpx2", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = parse_args(argv)
    paths = resolve_paths(args.home)
    if args.update or args.uninstall:  # before anything is opened or made
        return selfupdate.update() if args.update else uninstall(paths)
    paths.ensure()
    setup_logging(paths, args.debug)

    created = not paths.config_file.exists()
    try:
        config = load_config(paths.config_file)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2
    t = Translator()

    if args.set_key:
        return set_key(args.set_key, config, KeyStore(paths.key_file))
    if args.eval_roleplay or args.eval_memory or args.eval_selector or args.regrade:
        return asyncio.run(eval_roleplay(args, config, paths))

    notes = [t("config_created", path=paths.config_file)] if created else []
    try:
        return asyncio.run(run(args, config, paths, t, notes))
    except KeyboardInterrupt:
        return 130


def uninstall(paths: AppPaths) -> int:
    try:
        config = load_config(paths.config_file, create=False)
    except ConfigError:
        config = Config()
    known = {*tomllib.loads(DEFAULT_CONFIG_TOML)["providers"], *config.providers}
    return selfupdate.uninstall(paths, known)


def set_key(provider: str, config: Config, keys: KeyStore) -> int:
    if provider not in config.providers:
        print(f"unknown provider '{provider}' (configured: {', '.join(config.providers)})")
        return 2
    pc = config.providers[provider]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", getpass.GetPassWarning)
            key = getpass.getpass(f"API key for {provider} (input hidden): ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        key = ""
    if not key:
        print("no key entered")
        return 1
    try:
        asyncio.run(verify_key(provider, pc, key))
    except ProviderError as e:
        if e.status in (401, 403):
            print(f"the key was rejected by {provider}; nothing was saved")
            return 1
        print(f"could not verify the key ({e}); saving it anyway")
    try:
        where = keys.save(provider, key)
    except Exception as e:
        env = pc.api_key_env or f"{provider.upper()}_API_KEY"
        print(f"could not store the key: {e}")
        print(f"use an environment variable instead, e.g. {env}=<your key>")
        return 1
    place = "the OS keychain" if where == SOURCE_KEYCHAIN else str(keys.file)
    print(f"saved the key for {provider} in {place}")
    if pc.api_key_env and os.environ.get(pc.api_key_env):
        print(f"note: the {pc.api_key_env} environment variable is set and takes priority")
    return 0


def starts_at_home(args: argparse.Namespace) -> bool:
    """The home screen, unless the command line says where to go (or changes the model of
    the latest chat)."""
    return not (args.char or args.session or args.new or args.model)


async def open_app(
    args: argparse.Namespace, config: Config, paths: AppPaths, t: Translator, notes: list[str]
) -> ChatService:
    """Everything a front end needs: files synced, memory started, a session open and a
    model chosen. Raises ChatError/ValueError with a message for the user."""
    tz = resolve_tz(config.memory.timezone)
    library = Library(paths.data_dir)
    store = Store(paths.db_file, tz=tz, library=library)
    library.sync(store)  # files are the source of truth; quick when nothing changed
    registry = ProviderRegistry(config, KeyStore(paths.key_file))
    memory = MemoryEngine(config, store, registry) if config.memory.enabled else None
    if memory is not None:
        await memory.start_semantic(paths.data_dir / "models")
    chat = ChatService(config, store, registry, memory)
    chat.seed_builtin_characters()
    if args.char:
        char = store.find_character(args.char, "ai")
        if char is None:
            raise ChatError(f"no character matches {args.char!r}")
        chat.new_session(character_id=char.id)
    elif args.session:
        chat.open_session(args.session)
    elif args.new:
        chat.new_session()
    else:
        chat.resume_or_create()

    if args.model:
        chat.set_model(args.model)
    elif chat.require_session().model is None:
        default = chat.default_model()
        if default:
            chat.set_model(default)
        else:
            ref = await registry.autodetect()
            if ref:
                chat.set_model(str(ref))
                notes.append(t("autodetected", model=str(ref)))
            else:
                notes.append(t("no_local"))
    if memory is not None and memory.undecided():
        notes.append(t("memory_no_models"))
    return chat


async def close_app(chat: ChatService) -> None:
    chat.close()
    if chat.memory is not None:
        await chat.memory.aclose()
    await chat.registry.aclose()
    chat.store.close()


async def eval_roleplay(args: argparse.Namespace, config: Config, paths: AppPaths) -> int:
    from datetime import datetime

    from chatclient.evaluate_memory import run_memory_eval
    from chatclient.evaluate_roleplay import regrade, run_roleplay_eval

    store = Store(paths.db_file)
    last = store.kv_get("last_model") or ""
    for role in ("selector", "extractor"):  # as set in the app, unless named here
        saved = store.kv_get(MODEL_KEY.format(role=role))
        if name := getattr(args, role) or saved:
            setattr(config.models, role, "" if name == OFF else name)
    store.close()
    chat = args.model or config.models.chat or last
    if args.utility:  # e.g. keep everything local while config names a cloud utility model
        config.models.utility = chat if args.utility == "chat" else args.utility
    judge = args.judge or config.models.utility or chat
    if not chat and not args.eval_selector:
        print("error: no model; use -m provider:model", file=sys.stderr)
        return 1
    evals = paths.data_dir / "evals"
    if args.eval_selector:
        from chatclient.evaluate_selector import run_selector_eval

        if not config.models.selector:
            print("error: no selector; use --selector provider:model", file=sys.stderr)
            return 1
        out = evals / f"selector-{datetime.now():%Y%m%d-%H%M%S}.json"
        return 0 if await run_selector_eval(config, out) else 1
    kind = "memory" if args.eval_memory else "roleplay"
    out = evals / f"{kind}-{datetime.now():%Y%m%d-%H%M%S}.json"

    def find(name: str) -> Path:
        p = Path(name)
        return p if p.is_file() else evals / name

    compare = find(args.compare) if args.compare else None
    if args.eval_memory:
        await run_memory_eval(
            config,
            chat,
            paths.data_dir / "models",
            out,
            compare,
            memory=not args.no_memory,
            ask=not args.kept_only,
        )
        return 0
    if args.regrade:
        await regrade(config, judge, find(args.regrade), out, compare)
        return 0
    await run_roleplay_eval(
        config, chat, judge, paths.data_dir / "models", out, compare, memory=not args.no_memory
    )
    return 0


async def run(
    args: argparse.Namespace, config: Config, paths: AppPaths, t: Translator, notes: list[str]
) -> int:
    try:
        chat = await open_app(args, config, paths, t, notes)
    except (ChatError, ProviderError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2 if isinstance(e, ValueError) else 1
    try:
        if args.serve:
            from chatclient.serve import serve_stdio

            await serve_stdio(chat, notes)
            return 0

        if args.prompt is not None:
            return await one_shot(chat, args.prompt, t)

        from chatclient.ui.render import enable_windows_vt
        from chatclient.ui.repl import run_repl

        enable_windows_vt()
        if config.images.inline == "auto":
            from chatclient.ui import sixel

            sixel.ask_terminal()  # can it draw pictures? (asked before the prompt reads input)
        await run_repl(chat, t, paths, notes, starts_at_home(args))
        return 0
    except (ChatError, ProviderError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        await close_app(chat)


async def one_shot(chat: ChatService, prompt: str, t: Translator) -> int:
    if chat.require_session().model is None:
        print(t("no_model"), file=sys.stderr)
        return 1
    result = TurnResult()
    try:
        async for ev in chat.send(prompt, result):
            if ev.text:
                sys.stdout.write(ev.text)
                sys.stdout.flush()
    finally:
        sys.stdout.write("\n")
    if os.environ.get("CHATCLIENT_STATS"):
        print(f"[{result.model} · {result.elapsed:.2f}s]", file=sys.stderr)
    return 0
