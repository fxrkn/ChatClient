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
    repl = Repl(chat, Translator(), paths)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text(keys)
        await repl.run([])
    return repl


async def test_repl_chat_and_commands(chat, tmp_path, capsys):
    keys = (
        "hello world\r"
        "/set temperature 0.4\r"
        "/regen\r"
        "/chats\r\r"  # the list, Enter: the current one
        "/search world\r"
        "/new\r"  # no characters: nothing to ask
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
        "/new alpha\r"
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
        "*Folds the nets.* You're early.\r"  # first message typed by hand
        "\r"  # save and start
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


async def test_repl_character_export_import(chat, tmp_path, capsys):
    keys = (
        "/char new\r"
        "Mo\r"
        "\r\r\r"  # content, age, gender skipped
        "a baker\r"  # who
        "\r"  # how it starts: skipped
        "*Waves.* Hi!\r"
        "\x1b[B\r"  # save, without starting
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


async def test_new_and_chats_choose_with_whom_and_where_to_go_on(chat, tmp_path, capsys, shipped):
    chat.seed_builtin_characters()
    chat.set_model("echo:echo")
    plain = chat.require_session().id
    await run_script(chat, tmp_path, "/new alpha\rhello\r/quit\r")
    alpha = chat.require_session()
    assert alpha.character_id == chat.store.find_character("alpha").id

    await run_script(chat, tmp_path, "/new\r\r/quit\r")  # Enter: the same character again
    again = chat.require_session()
    assert again.id != alpha.id and again.character_id == alpha.character_id
    await run_script(chat, tmp_path, "/new\rplain\r/quit\r")
    assert chat.require_session().character_id is None
    count = len(chat.store.list_sessions())

    await run_script(chat, tmp_path, f"/chats {alpha.id}\r/quit\r")
    assert chat.require_session().id == alpha.id and len(chat.history()) == 3
    chat.store.update_session(plain, title="Groceries")
    await run_script(chat, tmp_path, "/chats grocer\r/quit\r")  # the only match: no list
    assert chat.require_session().id == plain
    await run_script(chat, tmp_path, "/switch alpha\r\x03/sessions\r\x03/quit\r")  # old names
    capsys.readouterr()

    await run_script(chat, tmp_path, "/char alpha\r/new nobody\r/new\r\x03/quit\r")
    out = capsys.readouterr().out
    assert "/chats Alpha goes on" in out and "No character matches 'nobody'" in out
    assert chat.require_session().id == plain  # none of these opened a chat
    assert len(chat.store.list_sessions()) == count
