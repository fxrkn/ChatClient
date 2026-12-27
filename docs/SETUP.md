## Setup

### Install

Windows (PowerShell):

```powershell
irm https://raw.githubusercontent.com/fxrkn/ChatClient/main/install.ps1 | iex
```

Linux / macOS:

```bash
curl -LsSf https://raw.githubusercontent.com/fxrkn/ChatClient/main/install.sh | sh
```

Then type `chatclient`. On the first start it asks which model to use and helps you make a
character.

You need nothing else: the script gets [uv](https://docs.astral.sh/uv/), which brings its own
Python and keeps ChatClient apart from everything else on the computer (about 250 MB). It works
on Windows 10/11, Linux and macOS; on Windows, Windows Terminal is the best place to run it.

| | |
|---|---|
| Update | `chatclient --update` (or the line above again). The home screen says when there is a new version |
| Uninstall | `chatclient --uninstall` |

Neither touches your characters, chats and settings (see [Data](#data)), unless you answer the
uninstaller with `delete all`. To know about new versions, an installed ChatClient reads the
version number on GitHub once a day; it sends nothing about you.

The first run creates a commented config file; `/config` inside the app shows where it is.

### Models

**Local (free):** install [Ollama](https://ollama.com/download), then pull a model:

```bash
ollama pull qwen3.5:4b
```

ChatClient finds a running Ollama, LM Studio or llama.cpp server automatically.

**Cloud:** add your API key from inside the app (the key is checked before it is saved):

```
/key set openrouter
```

Keys are stored in the OS keychain (Windows Credential Manager, macOS Keychain,
GNOME Keyring/KWallet). Where no keychain is available, for example on a Linux server,
they go to `keys.json` in the config folder, readable only by your user.
Environment variables such as `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`,
`OPENAI_API_KEY` or `GEMINI_API_KEY` also work and take priority.

### Data

Characters, personas and chats are plain files in your user data folder
(Windows: `%LOCALAPPDATA%\ChatClient`, Linux: `~/.local/share/ChatClient`):

```
characters/<name>/card.json, chats/*.jsonl, notes.jsonl
personas/<name>/persona.json
plain-chats/*.jsonl          (chats without a character)
```

`/open` shows a folder, `/char export` and `/import` move characters and chats between
machines. For a portable install (e.g. on a USB stick), install from the source (see
[Development](#development)) and create an empty file named `portable` next to the `.venv` folder: data then goes to `ChatClientData` beside it.

### Memory

In a long chat the character still knows what happened early on, once you choose the model
that makes the notes, a good one:

```
/memory extractor
```

How it works: [DOCUMENTATION.md](DOCUMENTATION.md#memory).

### Pictures (optional)

```
/pic setup            # a wizard: local (ComfyUI) or online (an image model)
/pic                  # draw the current moment, in the background
```

Local pictures need a running [ComfyUI](https://github.com/comfyanonymous/ComfyUI); the
wizard makes the workflow. To use your own, save it with **Save (API Format)** and give
the file: `/pic setup "C:\path\to\workflow.json"`.

Pictures appear inside the terminal where it can draw them (Sixel: Windows Terminal
1.22+, WezTerm, foot, mlterm…); elsewhere they open in the image viewer. All commands:
[DOCUMENTATION.md](DOCUMENTATION.md#pictures).

### Development

```bash
git clone https://github.com/fxrkn/ChatClient.git
cd ChatClient
python -m venv .venv                 # Python 3.11 or newer
.venv/bin/pip install -e ".[dev]"    # Windows: .venv\Scripts\pip
.venv/bin/pytest
.venv/bin/ruff check src tests
```

`CHATCLIENT_SOURCE=<folder or zip address>` makes the install scripts use another copy, for
example your own.

Measuring with real models (online ones cost money):

```bash
chatclient --eval-selector --selector ollama:qwen3.5:4b   # does it pick the right notes?
chatclient --eval-memory -m <chat model> --selector <model> --extractor <model>
chatclient --eval-roleplay -m <chat model> --judge <judge model>
chatclient --eval-roleplay ... --compare roleplay-<earlier>.json   # before/after a change
chatclient --regrade roleplay-<earlier>.json --judge <model>       # same replies, new judge
```

Results are saved in the data folder under `evals/`. The judge is a model: compare runs,
don't read one number on its own.
