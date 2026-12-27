![ChatClient](banner.png)

# ChatClient — documentation

**Quick links:**
[Keys](#typing-and-keys) ·
[Chats](#chats) ·
[Replies](#replies) ·
[Models](#models-and-providers) ·
[Characters](#characters-and-personas) ·
[Content & privacy](#content-and-privacy) ·
[Memory](#memory) ·
[Pictures](#pictures) ·
[Files](#files-import-and-export) ·
[Look](#look) ·
[Starting the app](#starting-the-app)

Everything the app can do, by topic. Installation is in [SETUP.md](SETUP.md); the
protocol for other front ends is in [PROTOCOL.md](PROTOCOL.md). Inside the app, `/help`
lists the everyday commands, `/help all` every one, and **Ctrl+P** opens a searchable command palette.

## Typing and keys

| Key | Does |
|---|---|
| Enter | send |
| Alt+Enter | new line in the same message |
| Ctrl+C | stop the reply being written (what was written is kept) |
| Alt+← / Alt+→ (or Ctrl+← / Ctrl+→), on an empty line | previous / next version of the last reply; past the newest, a new one is written |
| Ctrl+P | command palette |
| Ctrl+L | redraw the screen (panel layout: the picture comes back too) |
| Ctrl+D or `/quit` | exit |
| mouse wheel, PageUp / PageDown | scroll the chat; older messages come in at the top (panel layout) |
| mouse wheel over the panel, Alt+PageUp / Alt+PageDown | scroll the side panel when it is taller than the screen (panel layout) |
| drag the `│` between chat and panel, Alt+, / Alt+. | make the side panel wider or narrower (panel layout; also `/layout width <n>`) |

What a command prints is not part of the story, so it is shown apart from it and goes away:

- a short answer ("Note saved…") appears above the input box for a few seconds; a warning
  stays until you send the next line;
- a long one (`/prompt`, `/help`, `/models`…) opens on a page in front of the chat: ↑/↓,
  PageUp / PageDown or the wheel scroll it, Esc goes back to the chat as it was.

In the one-column layout, long answers of the commands that only show something open on such
a page too; the rest is printed under the chat, because what a terminal has printed can't be
taken back.

The bar at the bottom shows the chat, the model, how many notes went with the last reply and
how full the prompt was (at 100% the oldest messages are left out). An active `/note` has a
line of its own there. Speed and token counts are at the end of `/prompt`.

An unsent message is kept as a draft and comes back the next time you open the chat.
Actions written between asterisks (`*smiles*`) are shown in their own style.

## Chats

The app opens on a home screen: a greeting, and under it **Continue** (the latest chat),
**New** (with whom), **Chats** (all of them) and **Characters** (the chats with one, or a new
character), and **Type Command**. Choose with ↑/↓ or by typing the name, then Enter; Esc goes
back, Ctrl+D quits. `/home` in a chat brings you here again.

**Type Command** (or just `/`) is a command line: the list narrows as you type, Tab completes,
Enter runs. It has the commands that need no open chat, such as `/model`, `/import` or
`/theme`; one that works on a chat (`/undo`, `/note`…) is typed in that chat.
Starting with `-n`, `-c`, `-s` or `-m` skips it.

| Command | Does |
|---|---|
| `/home` | back to the home screen |
| `/chats [name]` | your chats, the latest first: choose one to go on where it stopped. A name narrows the list, and opens the chat if it is the only one (`/chats 12`: by number) |
| `/new [name]` | start a new chat with a character; without a name it asks with whom, or with nobody |
| `/rename <title>` | rename this chat |
| `/delete <id>` | delete a chat (its number is in `/chats`) |
| `/delete chats` | delete every chat with its notes; the characters and their pictures stay |
| `/delete all` | delete every character, persona, chat, note and picture; settings, keys and exports stay |
| `/history [n]` | show the last n messages (with their pictures) |
| `/search <text>` | search this chat (`/search --all <text>`: every chat) |
| `/export [md\|html\|txt\|jsonl]` | save the chat; `jsonl` can be imported again anywhere |
| `/copy [all]` | copy the last reply (or the whole chat) to the clipboard |

## Replies

| Command | Does |
|---|---|
| `/regen [provider:model]` | write a new version of the last reply (optionally with another model, just this once) |
| `/prev`, `/next` | step through the versions of the last reply |
| `/continue` | let the character carry on where the reply stopped |
| `/edit` | change your last message and get a new reply (`/edit reply`: fix the character's reply by hand) |
| `/undo` | take back the last exchange |
| `/ooc <message>` | talk to the AI out of character (about the story, not in it) |
| `/note [text\|off]` | your own note, sent with every message of this chat until `/note off`, e.g. `/note Ali leads the story for now` or `/note Mira takes the lead` (at most 300 characters; `/note` shows it) |

Nothing is rewritten behind your back: when a reply misses (the model declined, or it
repeats itself), `/regen` writes a new one, with another model if you like; the earlier
version stays available with `/prev`.

## Models and providers

| Command | Does |
|---|---|
| `/model [provider:model]` | change the chat model: a list to choose from, narrowed as you type (part of a name works too) |
| `/models` | list the models of every provider |
| `/providers` | the configured providers |
| `/free` | find a free OpenRouter model that works right now |
| `/key [set\|remove] <provider>` | manage API keys (kept in the system keychain) |
| `/utility [provider:model\|chat\|reset]` | the model for story summaries and picture prompts; a fast, cheap one is best |
| `/set [name value]` | generation settings for this chat, e.g. `/set temperature 0.9`, `/set max_tokens 600` |
| `/system [text]` | this chat's system prompt (in character chats: the narration rules) |

## Characters and personas

| Command | Does |
|---|---|
| `/char` | which character this chat is with |
| `/char list` | all characters |
| `/char new` | create one: seven questions on one screen, the last tab shows all answers and saves |
| `/char <name>` or `/char show [name]` | show the card (to chat: `/chats <name>` or `/new <name>`) |
| `/char edit` | edit every field |
| `/char ai [first_mes\|mes_example\|description]` | let the AI rewrite one field |
| `/char color <#rrggbb\|auto>` | the colour of the character's name |
| `/char export [name] [card]` | a .zip with the card, chats, memory and pictures (`card`: the card alone) |
| `/char import <file>` | a .zip, a folder, or a community card (.json / .png) |
| `/char delete [name]` | delete a character with all its chats, notes and pictures (without a name: the one you are talking to); asks first |
| `/persona [set\|clear\|export\|import <file>]` | who you are, for the characters (name, age, description) |

The questions of `/char new` are tabs in one row (✓ answered, ! something is wrong). ←/→ or
Tab / Shift+Tab go to any of them, before and after answering, and A / D do where nothing is
typed; Enter goes on to the next. While you type, ←/→ move in the text. Only the name is
needed. On Opening, Ctrl+G lets the AI write the first message, as often as you like; it can
be edited like the rest. Esc twice throws the character away.

Characters live in `characters/<name>/` as plain files (`card.json`, `chats/`,
`notes.jsonl`, `images/`); `/open` shows the folder.

## Content and privacy

| Command | Does |
|---|---|
| `/content standard\|mature` | mature: adult fiction without lectures or disclaimers (set per character when chatting with one) |
| `/private [on\|off]` | nothing from this chat is noted; what memory took from it is deleted. Turned off again, what was said in private stays unread |

Mature characters must have a stated age of 18 or older; every character in sexual
content is an adult, and pictures follow the same rule.

## Memory

The character keeps short notes about what was said: people and things, plans, promises,
what changed. They go with every reply, oldest first, each with the words it comes from, so a chat picked up again weeks later still knows its past. Your message itself
goes to the model as you wrote it.

Every chat is a story of its own: a new chat starts without notes, also with a character
you know. To go on with an old story, open its chat (`/chats`).

The notes may fill a quarter of the prompt: about 8,000 tokens with the 32,000 set for
online providers, 1,800 with the 8,192 of a local model. A larger window
(`/set context_tokens 120000`, or `context_tokens` of the provider in `config.toml`) makes
more room, for the history too, but everything in the prompt is paid for again with every
message.

Two models work on this, and you choose them:

- **The extractor** makes the notes. It reads the conversation in the background, after
  about 1,500 tokens of new text and when you leave a chat. Take a good model: what it gets
  wrong stays until you correct it. A small local one is allowed, but it makes more mistakes.
- **The selector** is only needed once there are more notes than fit. The pinned and the
  newest ones then still go with every reply, and before each reply it picks up to three of
  the others. Take a small, fast model. The one local model measured so far (Qwen3.5 9B)
  also picks notes nobody needs: try yours with `--eval-selector` first.

```
/memory extractor anthropic:claude-sonnet-5-6
/memory selector anthropic:claude-haiku-5-5
```

Until you choose an extractor, only what you write with `/memory add` is remembered; no
other model steps in by itself. Both see parts of your chats, never those of a private chat.

| Command | Does |
|---|---|
| `/memory` | list the notes |
| `/memory <text>` | search them |
| `/memory show <#>` | a note with the words it was made from |
| `/memory add <text>` | write one by hand |
| `/memory edit <#> <text>` | correct one; your wording is never replaced by the extractor |
| `/memory delete <#>` | forget it; it isn't noted again from the same words |
| `/memory pin\|unpin <#>` | keep it in the prompt even when not all notes fit |
| `/memory restore <#>` | bring back a note that a newer one replaced |
| `/memory selector\|extractor [provider:model\|off]` | the two models (a list without a name) |
| `/memory wait [seconds]` | how long a reply waits for the selector (2 at first; 0 = never) |
| `/memory status` | models, counts, background work, recent errors |
| `/memory run` | read everything unread in this chat now |
| `/recall <text>` | test which notes the selector would pick for a message |
| `/summary` | the story so far |
| `/prompt` | exactly what the model was sent for the last reply: the system prompt, the history, and the notes next to your message; then its speed and token counts, and the numbers of the notes that went with it, which are kept with the reply |

If the selector isn't done in time, the reply goes out without its pick, which then helps
the next one. With a local model that is slower than two seconds, raise the wait.

Every note rests on a quote that is really in the chat; a note without one is thrown
away. When something changes (you moved), the newer note replaces the older one, which
stays in `/memory` marked as replaced. Undoing a message also takes back its notes.
Deleting a chat deletes its notes.

Notes from before this version: those you pinned or wrote by hand came along. The rest
is still in each character's `memory.jsonl`, unused.

A story keeps its own time. The character isn't told the date or how long you were away:
close the app in the middle of an evening, and it is still that evening when you come back.
To move on, write it ("The next morning..."). A chat without a character does know the date.

## Pictures

Pictures of the current moment, made in the background while you keep chatting —
locally with ComfyUI, or online with an image model through OpenRouter.

| Command | Does |
|---|---|
| `/pic setup` | a wizard: local or online, address, model, model type; nothing to export |
| `/pic setup <workflow.json>` | use your own ComfyUI workflow (saved with Save (API Format)) |
| `/pic [what to show]` | draw the scene; the wish is worked into the prompt |
| `/pic +tags` | tags used exactly as written (`/pic +pov, close-up`); with only tags, nothing else is added but the look |
| `/pic again` | the last picture again with a new seed (quick) |
| `/pic show` | show the latest picture again |
| `/pic auto [on\|off]` | a picture by itself whenever the model sees a new moment |
| `/pic look [tags\|reset]` | the character's fixed look, used in every picture |
| `/pic extra [tags\|reset]` | tags added to every picture of this character (e.g. a LoRA's trigger word) |
| `/pic inline [auto\|sixel\|off]` | inside the terminal (Sixel) or in the image viewer |
| `/pic info` | what the local workflow uses |
| `/pic model [n\|name]` | choose the checkpoint (a list without a name) |
| `/pic lora [n\|name] [strength]` / `/pic lora off` | add or remove LoRAs |
| `/pic vpred on\|off` | v-prediction, for checkpoints with "vpred" in the name |
| `/pic set cfg=7 steps=24 sampler=dpmpp_2m scheduler=karras size=512x768` | sampler settings and size |

Pictures are saved in the character's `images/` folder with how they were made, belong
to the reply they show, and come back when the chat is reopened. `/pic setup` warns
about settings that ruin pictures (a cfg near 1 ignores the prompt; above 12 burns it).

## Files, import and export

| Command | Does |
|---|---|
| `/open [character\|data\|characters\|personas\|plain-chats\|exports]` | show a folder in the file manager |
| `/export all` | everything in one .zip in `exports/`: characters, personas, chats, notes, pictures |
| `/import <file>` | a character (.zip / folder / .json / .png), a persona, a chat (.jsonl), or a file made by `/export all` |
| `/config` | where the config file and the data folders are |

What you make is kept apart from the app, as plain files in the data folder:
`characters/` (cards, their chats, notes, pictures), `personas/` and `plain-chats/` (chats
without a character). The database next to them is an index, built again from these files.

Something imported that already exists comes in as a copy. Private chats, and pictures
drawn in them, never leave in the export of a character.

`/export all` is your own backup, so private chats are in it: mind whom you give it to.
Settings and API keys are not. Importing it puts back what is missing and leaves what is
here alone. `/delete chats` and `/delete all` ask you to type the words to confirm; they
can't be undone.

## Look

| Command | Does |
|---|---|
| `/theme [name]` | colour theme |
| `/layout [inline\|panel\|width <n>]` | `inline`: one column, like a normal terminal program; `panel`: full screen, the chat on the left and the character beside it; `width <n>`: the panel's width in columns (saved) |
| `/clear` | clear the screen (nothing is deleted) |
| `/setup` | run the first-time setup again |
| `/help` | the everyday commands (`/help all`: every one, `/help pic`: those of one) |

**The panel layout** (`/layout panel`, or `layout = "panel"` under `[ui]` in
`config.toml`) shows next to the chat: the latest picture, the character's name, age
and personality, and up to five notes (pinned ones first). It is updated after every reply and whenever
memory learns something new. The mouse wheel or PageUp / PageDown scroll the chat;
scrolling past the top brings in older messages. When the panel is taller than the
screen, a hint (↓) says so; the wheel over the panel or Alt+PageUp / Alt+PageDown
scroll it (a sharp picture is shown while it is fully in view). To copy text, drag over it with
the left mouse button: the selection is highlighted and copied to the clipboard when
you let go (a short note appears in the status line; a click clears it). Questions (the character wizard) are
asked in the input box; lists to pick from open above it and narrow as you type. In a terminal that draws pictures (Sixel) the picture is
shown sharp; elsewhere as a small coloured preview. The panel's width is set by
dragging the `│` between chat and panel with the mouse, by Alt+, (narrower) and Alt+.
(wider), or by `/layout width <n>`; the choice is saved (`panel_width` under `[ui]` is
the default). The panel is at least 20 columns wide and the chat keeps at least 40; in
a terminal narrower than 80 columns the chat is shown alone. `/pic show`
opens the full picture in the image viewer.

## Starting the app

```
chatclient [-m provider:model] [-c character] [-s session-id] [-n] [--home DIR]
chatclient -p "a question"            # one answer, then exit
chatclient --set-key openrouter       # store an API key
chatclient --serve                    # for other front ends (docs/PROTOCOL.md)
chatclient --eval-roleplay -m provider:model --judge provider:model [--compare file]
chatclient --eval-selector --selector provider:model
chatclient --eval-memory -m provider:model [--selector …] [--extractor …] [--no-memory] [--compare file]
```

`--eval-selector` asks a selector model about 36 invented messages and counts how often
it picks a needed note (wanted: 85%), stays quiet when none is needed (90%) and how long
it takes (nine in ten within 2 seconds). Try it before trusting a small model.

`--eval-memory` plays a few days of chat into a throw-away database, with memory at
work as in the app, then asks questions whose answers are off screen by then: a fact the message doesn't name, a fact that changed, a detail,
and things that never happened. Code checks the replies (no judge model), and for a
miss says whether memory sent the answer to the model at all. Results are saved under
`evals/` in the data folder.

Settings that rarely change live in `config.toml` (`/config` shows where); most can be
changed from inside the app with the commands above.
