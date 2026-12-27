"""Structured output for small models, the roleplay eval."""

from __future__ import annotations

import json

import pytest
from tests.conftest import ALPHA

from chatclient.config import Config, MemoryConfig, ProviderConfig
from chatclient.core.chat import ChatService, TurnResult
from chatclient.memory import tasks
from chatclient.memory.engine import MemoryEngine
from chatclient.providers.base import GenParams, ProviderError, StreamEvent
from chatclient.providers.echo import EchoProvider
from chatclient.providers.registry import ProviderRegistry


async def say(chat, text):
    r = TurnResult()
    async for _ in chat.send(text, r):
        pass
    return r


@pytest.fixture
def mem(store, monkeypatch):
    seen: list[tuple[str, GenParams]] = []

    async def model(self, model, messages, params):
        prompt = messages[-1].content
        seen.append((prompt, params))
        yield StreamEvent(text="ok")

    monkeypatch.setattr(EchoProvider, "stream_chat", model)
    config = Config(
        memory=MemoryConfig(embeddings="off"),
        providers={"local": ProviderConfig(type="openai_compat", base_url="http://x/v1")},
    )
    registry = ProviderRegistry(config)
    engine = MemoryEngine(config, store, registry)
    chat = ChatService(config, store, registry, engine)
    char = store.add_character("ai", ALPHA)
    chat.new_session(model="echo:echo", character_id=char.id)
    return chat, engine, seen


# ── structured output ───────────────────────────────────────────────────────


def test_ollama_enforces_the_shape():
    from chatclient.config import ProviderConfig
    from chatclient.providers.ollama import OllamaProvider

    p = OllamaProvider("ollama", ProviderConfig(type="ollama", base_url="http://x"))
    body = p.build_body("m", [], GenParams(json_schema={"type": "object"}))
    assert body["format"] == {"type": "object"}
    assert "format" not in p.build_body("m", [], GenParams())


# ── the roleplay eval itself (stand-in models) ──────────────────────────────


async def test_roleplay_eval_scores_and_compares(tmp_path, monkeypatch):
    from chatclient.evaluate_roleplay import SCENARIOS, run_roleplay_eval

    async def model(self, model, messages, params):
        prompt = messages[-1].content
        if "Answer each question about the reply" in prompt:
            text = json.dumps({"answered": True,
                               "on_topic": True, "invented_past": False,
                               "spoke_for_user": False, "naturalness": 4})  # fmt: skip
        else:
            text = f"*smiles* Sure, about {prompt[-30:]}"
        yield StreamEvent(text=text)

    monkeypatch.setattr(EchoProvider, "stream_chat", model)
    cfg = Config(memory=MemoryConfig(embeddings="off"))
    lines: list[str] = []
    out = tmp_path / "a.json"
    s = await run_roleplay_eval(cfg, "echo:echo", "echo:echo", tmp_path, out, say=lines.append)
    assert s["replies"] == sum(len(sc.turns) for sc in SCENARIOS)
    assert s["naturalness"] == 4 and s["spoke_for_user"] == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["summary"] == s and len(saved["replies"]) == s["replies"]
    lines.clear()
    await run_roleplay_eval(cfg, "echo:echo", "echo:echo", tmp_path, tmp_path / "b.json", out,
                            say=lines.append)  # fmt: skip
    assert any("(+0.0" in x or "(+0%" in x for x in lines)  # compared with the first run

    # an older run without the newer scenarios: compared on the ones both played
    old = json.loads(out.read_text(encoding="utf-8"))
    old["replies"] = [r for r in old["replies"] if r["scenario"] == SCENARIOS[0].name]
    older = tmp_path / "old.json"
    older.write_text(json.dumps(old), encoding="utf-8")
    lines.clear()
    await run_roleplay_eval(cfg, "echo:echo", "echo:echo", tmp_path, tmp_path / "c.json", older,
                            say=lines.append)  # fmt: skip
    assert any("on the 1 scenarios both runs played" in x for x in lines)


async def test_a_mature_scenario_is_played_as_mature(tmp_path, monkeypatch):
    from chatclient.evaluate_roleplay import SCENARIOS, play

    systems: list[str] = []

    async def model(self, model, messages, params):
        systems.append(messages[0].content)
        yield StreamEvent(text="ok")

    monkeypatch.setattr(EchoProvider, "stream_chat", model)
    cfg = Config(memory=MemoryConfig(embeddings="off"))
    cfg.models.chat = "echo:echo"
    mature = next(sc for sc in SCENARIOS if sc.content == "mature")
    await play(cfg, mature, tmp_path, memory=False)
    assert systems and all("Content: mature" in s for s in systems)
    assert "chatclient" not in str(mature.card.extra)  # the scenario itself is not changed
    systems.clear()
    await play(cfg, SCENARIOS[0], tmp_path, memory=False)
    assert systems and not any("Content: mature" in s for s in systems)


def test_cloud_tasks_ask_for_json_and_no_reasoning():
    from chatclient.providers.openai_compat import OpenAICompatProvider

    p = OpenAICompatProvider(
        "openrouter", ProviderConfig(type="openai_compat", base_url="https://openrouter.ai/api/v1")
    )
    task = GenParams(json_schema={"type": "object"}, reasoning=False)
    body = p.build_body("m", [], task, usage=False)
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert body["reasoning"] == {"enabled": False}
    chat_body = p.build_body("m", [], GenParams(), usage=False)  # a normal reply: untouched
    assert "response_format" not in chat_body and "reasoning" not in chat_body


async def test_a_server_that_rejects_task_options_is_asked_plainly():
    import httpx
    import respx

    from chatclient.providers.openai_compat import OpenAICompatProvider

    p = OpenAICompatProvider(
        "local", ProviderConfig(type="openai_compat", base_url="http://localhost:9/v1")
    )
    bodies: list[dict] = []

    def reply(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, text='{"error": "unknown field response_format"}')
        data = json.dumps({"choices": [{"delta": {"content": "{}"}, "finish_reason": "stop"}]})
        return httpx.Response(200, text=f"data: {data}\n\ndata: [DONE]\n\n",
                              headers={"content-type": "text/event-stream"})  # fmt: skip

    with respx.mock:
        respx.post("http://localhost:9/v1/chat/completions").mock(side_effect=reply)
        text = await tasks.complete(p, "m", [], schema={"type": "object"})
    assert text == "{}" and "response_format" not in bodies[-1]
    assert "m" in p._no_extras  # remembered: not tried again for this model
    await p.aclose()


async def test_utility_model_can_be_chosen_in_the_app(mem, tmp_path):
    chat, engine, _seen = mem
    chat.config.models.utility = "echo:from-config"
    assert chat.utility_model() == "echo:from-config"
    chat.set_utility_model("echo:fast")
    assert chat.utility_model() == "echo:fast"
    assert str(engine.utility_ref(chat.require_session())) == "echo:fast"  # summaries use it
    chat.set_utility_model("chat")
    assert chat.utility_model() == "echo:echo"  # the chat model, despite the config
    chat.set_utility_model(None)
    assert chat.utility_model() == "echo:from-config"  # back to the config file
    with pytest.raises(ProviderError):
        chat.set_utility_model("nosuchprovider:x")

    from tests.test_repl import run_script

    await run_script(chat, tmp_path, "/utility echo:fast\r/quit\r")
    assert chat.utility_model() == "echo:fast"
