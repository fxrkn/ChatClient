"""``chatclient --update`` and ``--uninstall``, and the news of a new version.

This is for the app as the install scripts set it up: a uv tool. A copy run from the source
is updated by whoever put it there, so it never asks for news either.

The newest version is the one on the main branch, which is also what the install scripts
install: raising ``__version__`` there is all it takes to announce an update."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from chatclient import __version__
from chatclient.keys import KeyStore
from chatclient.paths import AppPaths

if TYPE_CHECKING:
    from chatclient.storage import Store

log = logging.getLogger(__name__)

RAW = "https://raw.githubusercontent.com/fxrkn/ChatClient/main"
VERSION_URL = f"{RAW}/src/chatclient/__init__.py"
CHECKED_KEY = "update_checked"  # the day of the last look
LATEST_KEY = "update_latest"  # the version seen then
DELETE_PHRASE = "delete all"

# What the app puts in its folders. Only these are deleted, never a whole folder: with
# CHATCLIENT_HOME it can be one that holds other things too. Exports are the user's copies.
OWN_FILES = (
    "characters", "personas", "plain-chats", "images", "models", "evals", "library.json",
    "chatclient.db*", "input_history.txt", "config.toml", "keys.json", "keys.tmp",
)  # fmt: skip


def installed_as_tool() -> bool:
    return (Path(sys.prefix) / "uv-receipt.toml").is_file()


# ── is there a new version? ─────────────────────────────────────────────────


def numbers(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", version))


def newer(store: Store) -> str:
    """The version to update to, as last seen, or ""."""
    latest = store.kv_get(LATEST_KEY) or ""
    return latest if installed_as_tool() and numbers(latest) > numbers(__version__) else ""


async def look(store: Store) -> None:
    """Ask GitHub, once a day. Nothing about the user is sent, and no answer is no problem."""
    today = date.today().isoformat()
    if not installed_as_tool() or store.kv_get(CHECKED_KEY) == today:
        return
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            reply = await client.get(VERSION_URL, headers={"User-Agent": "chatclient"})
            reply.raise_for_status()
    except httpx.HTTPError as e:
        log.info("no news about updates: %s", e)
        return
    if found := re.search(r'__version__ = "([\d.]+)"', reply.text):
        store.kv_set(LATEST_KEY, found[1])
        store.kv_set(CHECKED_KEY, today)


# ── --update, --uninstall ───────────────────────────────────────────────────


def update() -> int:
    if not installed_as_tool():
        print("This copy runs from its source folder: update it there (git pull).")
        return 1
    if os.name == "nt":
        after_exit(f"irm {RAW}/install.ps1 | iex")
        print("The update goes on in a new window.")
        return 0
    os.execvp("sh", ["sh", "-c", f"curl -LsSf {RAW}/install.sh | sh"])


def uninstall(paths: AppPaths, providers: Iterable[str]) -> int:
    if not installed_as_tool():
        print("This copy runs from its source folder: delete that folder to remove it.")
        return 1
    uv = find_uv()
    if uv is None:
        print("uv, which installed ChatClient, was not found. Run: uv tool uninstall chatclient")
        return 1
    print("This removes ChatClient. Your characters, chats, settings and API keys can stay,")
    print(f"for another time, in {paths.data_dir}\n")
    print(f"  Enter         keep them\n  {DELETE_PHRASE}    delete them too, for good")
    print("  Ctrl+C        cancel\n")
    try:
        answer = input("› ")
    except EOFError:  # nobody there to ask
        answer = ""
    except KeyboardInterrupt:
        print("\nNothing was removed.")
        return 130
    said = " ".join(answer.lower().split())
    if said not in ("", DELETE_PHRASE):
        print("Nothing was removed.")
        return 1
    if said:
        left = delete_data(paths, providers)
        for path in left:
            print(f"could not delete {path}", file=sys.stderr)
        if left:
            print("Close ChatClient everywhere and try again.", file=sys.stderr)
            return 1
        print("Your data is deleted.")
        if (paths.data_dir / "exports").is_dir():
            print(f"What you exported is still in {paths.data_dir / 'exports'}")
    if os.name == "nt":
        after_exit(f"& {quoted(uv)} tool uninstall chatclient")
        print("The rest goes on in a new window.")
        return 0
    os.execv(uv, [uv, "tool", "uninstall", "chatclient"])


def find_uv() -> str | None:
    if found := shutil.which("uv"):
        return found
    name = "uv.exe" if os.name == "nt" else "uv"
    folders = [os.environ.get("UV_INSTALL_DIR"), os.environ.get("XDG_BIN_HOME")]
    for folder in [*filter(None, folders), Path.home() / ".local" / "bin"]:
        if (path := Path(folder) / name).is_file():
            return str(path)
    return None


def delete_data(paths: AppPaths, providers: Iterable[str]) -> list[Path]:
    """Everything the app keeps, and the saved API keys. Returns what is still there."""
    keys = KeyStore(paths.key_file)
    for name in providers:
        keys.remove(name)
    folders = {paths.data_dir, paths.config_dir}
    found = [p for folder in folders for pattern in OWN_FILES for p in folder.glob(pattern)]
    found += paths.log_dir.glob("chatclient.log*")
    left = []
    for path in found:
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        except OSError as e:
            log.warning("could not delete %s: %s", path, e)
            left.append(path)
    for folder in (paths.log_dir, *folders):
        with contextlib.suppress(OSError):
            folder.rmdir()  # only when nothing else is in it
    return left


def quoted(text: str) -> str:
    """As a PowerShell string."""
    return "'" + text.replace("'", "''") + "'"


def waiting_script(action: str) -> str:
    """Windows can't replace a program that is running, so this waits until every ChatClient
    is closed, this one included."""
    programs = [str(Path(sys.prefix)) + os.sep]
    if command := shutil.which("chatclient"):
        programs.append(command)
    listed = ", ".join(quoted(p) for p in programs)
    return (
        f"$programs = @({listed}); "
        "function Test-Running { foreach ($p in Get-Process) { foreach ($q in $programs) { "
        "if ($p.Path -and $p.Path.StartsWith($q, 'OrdinalIgnoreCase')) { return $true } } } "
        "return $false }; "
        "Start-Sleep -Milliseconds 700; "
        "if (Test-Running) { Write-Host 'Waiting until ChatClient is closed...' }; "
        "while (Test-Running) { Start-Sleep -Milliseconds 300 }; "
        f"try {{ {action} }} catch {{ Write-Host $_ -ForegroundColor Red }}"
    )


def after_exit(action: str) -> None:
    script = waiting_script(action) + "; Write-Host ''; Read-Host 'Press Enter to close'"
    subprocess.Popen(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
    )
