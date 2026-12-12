"""Drive the REPL with scripted keystrokes (no real terminal needed)."""

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from chatclient.i18n import Translator
from chatclient.paths import resolve_paths
from chatclient.ui.repl import Repl


async def run_script(chat, tmp_path, keys: str) -> Repl:
    paths = resolve_paths(tmp_path)
    paths.ensure()
    repl = Repl(chat, Translator(), paths, show_stats=True)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text(keys)
        await repl.run([])
    return repl


async def test_repl_chat_and_commands(chat, tmp_path, capsys):
    keys = (
        "hello world\r"
        "/set temperature 0.4\r"
        "/regen\r"
        "/sessions\r"
        "/search world\r"
        "/new second\r"
        "/undo\r"
        "/nonsense\r"
        "/quit\r"
    )
    await run_script(chat, tmp_path, keys)
    out = capsys.readouterr().out
    assert "hello world" in out  # echo reply streamed
    assert "temperature = 0.4" in out
    assert "Unknown command" in out
    assert "nothing to undo" in out  # new session is empty
    sessions = chat.store.list_sessions()
    assert len(sessions) == 2
    first = next(s for s in sessions if s.session.title == "hello world")
    assert first.message_count == 3  # user + reply + regenerated reply (branch kept)
    assert first.session.params == {"temperature": 0.4}


async def test_repl_character_flow(chat, tmp_path, capsys, shipped):
    chat.seed_builtin_characters()
    keys = (
        "/char list\r"
        "/char use alpha\r"
        "hello\r"
        "/persona set\r"
        "Mira\r"
        "A wandering herbalist.\r"
        "/char new\r"
        "Theo\r"  # name
        "\r"  # content: skipped = standard
        "\r"  # age: skipped (fine for a standard character)
        "\r"  # gender: skipped
        "A grumpy fisherman from the coast, 40\r"  # who
        "Mira asks Theo for a boat ride on the pier at dawn\r"  # how it starts
        "n\r"  # no AI help
        "*Folds the nets.* You're early.\r"  # first message typed by hand
        "\r"  # save? (default yes)
        "\r"  # start now? (default yes)
        "/char\r"
        "/quit\r"
    )
    await run_script(chat, tmp_path, keys)
    out = capsys.readouterr().out
    assert "Alpha" in out and "Beta" in out  # list
    assert "Test greeting line" in out  # Alpha's greeting shown
    theo = chat.store.find_character("theo")
    assert theo is not None
    assert theo.card.description == "A grumpy fisherman from the coast, 40."
    assert theo.card.scenario == "Mira asks Theo for a boat ride on the pier at dawn."
    assert theo.card.personality == "" and theo.card.mes_example == ""
    s = chat.require_session()
    assert s.character_id == theo.id  # started chatting with the new character
    assert chat.persona().name == "Mira"
    assert chat.history()[0].content.startswith("*Folds the nets.*")
    assert "Character: Theo" in out


async def test_repl_wizard_ai_fill_and_export_import(chat, tmp_path, capsys, monkeypatch):
    from chatclient.providers.base import StreamEvent
    from chatclient.providers.echo import EchoProvider

    async def writer(self, model, messages, params):
        task = messages[-1].content
        text = (
            "<START>\n{{user}}: hi\n{{char}}: *nods* hey" if "<START>" in task else "*Waves.* Hi!"
        )
        yield StreamEvent(text=text)

    monkeypatch.setattr(EchoProvider, "stream_chat", writer)
    keys = (
        "/char new\r"
        "Mo\r"
        "\r\r\r"  # content, age, gender skipped
        "a baker\r"  # who
        "\r"  # how it starts: skipped
        "y\r"  # AI help: the opening line only
        "r\r"  # retry it
        "y\r"  # accept the retry
        "y\r"  # save
        "n\r"  # don't start now
        "/char export mo\r"
        "/quit\r"
    )
    await run_script(chat, tmp_path, keys)
    mo = chat.store.find_character("mo")
    assert mo.card.first_mes == "*Waves.* Hi!"
    assert mo.card.mes_example == ""  # no example lines for the model to copy
    exported = tmp_path / "exports" / "Mo.json"
    assert exported.is_file()
    capsys.readouterr()
    await run_script(chat, tmp_path, f'/char import "{exported}"\r/quit\r')
    assert "Imported Mo" in capsys.readouterr().out
    assert len([c for c in chat.store.list_characters() if c.name == "Mo"]) == 2


async def test_repl_theme_command_persists(chat, tmp_path, capsys):
    await run_script(chat, tmp_path, "/theme\r/theme warm\r/theme neon\r/quit\r")
    out = capsys.readouterr().out
    assert "soft" in out and "rose" in out  # list with samples
    assert "Theme: warm" in out and "Unknown theme 'neon'" in out
    assert chat.store.kv_get("ui_theme") == "warm"
    # a new REPL picks the saved theme up
    paths = resolve_paths(tmp_path)
    assert Repl(chat, Translator(), paths).theme.name == "warm"
    await run_script(chat, tmp_path, "/theme reset\r/quit\r")
    assert Repl(chat, Translator(), paths).theme.name == chat.config.ui.theme


async def test_repl_multiline_with_alt_enter(chat, tmp_path):
    await run_script(chat, tmp_path, "line one\x1b\rline two\r/quit\r")
    user = chat.history()[0]
    assert user.content == "line one\nline two"


async def test_character_wizard_mature_needs_an_adult_age(chat, tmp_path, capsys):
    from chatclient.characters import card_content

    answers = [
        "/char new", "Kai", "2",   # name, content: mature
        "16", "31",                 # under 18 is asked again
        "1", "runs a bar",          # gender, who
        "old friends who kissed once, at his flat",  # how it starts
        "n", "Hi.", "y", "n",       # no AI help, opening line, save, don't start
        "/quit",
    ]  # fmt: skip
    await run_script(chat, tmp_path, "\r".join(answers) + "\r")
    out = capsys.readouterr().out
    assert "18 or older" in out
    kai = chat.store.find_character("Kai")
    assert kai is not None and card_content(kai.card) == "mature"
    assert kai.card.description.startswith("{{char}} is a 31-year-old man.")
    assert kai.card.scenario == "Old friends who kissed once, at his flat."
    assert "initiative" not in kai.card.personality.lower()  # no behaviour lines added
