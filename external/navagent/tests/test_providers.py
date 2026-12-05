"""Exercise each native HTTP protocol and real in-process MCP tool exchange."""

import base64
import io
import json

import httpx
import numpy as np
from PIL import Image
import pytest

from navagent.runtime import BRIEFING, NavAgentRuntime
from navagent.settings import resolve_model, resolve_reasoning_effort


MODELS = {"gemini": "gemini-4-hydrogen", "openai": "gpt-6.2-sol", "anthropic": "claude-sonnet-5-5"}
KEY = "mock-provider-key"


def plan(runtime):
    frames = [np.full((256, 416, 3), (i * 40, 11, 55), np.uint8) for i in range(4)]
    route = np.array([[-16, -3], [-8, -1], [0, 0], [8, 1], [16, 3]])
    return runtime.plan(frames, "Follow the path", route, np.zeros((16, 4)))


def tool_call(provider, name, call_id, arguments):
    if provider == "openai":
        return {
            "type": "function_call",
            "id": "fc_" + call_id,
            "call_id": call_id,
            "name": name,
            "arguments": json.dumps(arguments),
        }
    if provider == "anthropic":
        return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}
    return {"type": "function_call", "id": call_id, "name": name, "arguments": arguments}


def response(provider, items):
    if provider == "openai":
        return {"status": "completed", "output": items}
    if provider == "anthropic":
        return {"stop_reason": "tool_use", "content": items}
    return {"status": "requires_action", "steps": items}


@pytest.mark.parametrize(("provider", "model"), MODELS.items())
def test_multimodal_tool_continuation(provider, model):
    requests = []
    actions = [[i / 10, 0.2, 0.0, 0.1] for i in range(1, 17)]
    observe = tool_call(provider, "observe", "again", {})
    # Reasoning signatures must survive a second API call with no stored conversation.
    thought = {
        "gemini": {"type": "thought", "signature": "signed", "text": "check sidewalk width"},
        "openai": {
            "type": "reasoning",
            "id": "rs_example",
            "summary": [{"type": "summary_text", "text": "check sidewalk width"}],
            "encrypted_content": "sealed",
        },
        "anthropic": {"type": "thinking", "thinking": "check sidewalk width", "signature": "signed"},
    }[provider]

    def endpoint(request):
        body = json.loads(request.content)
        requests.append(body)
        assert body["model"] == model and [tool["name"] for tool in body["tools"]] == ["observe", "step"]
        auth = [name for name in ("authorization", "x-api-key", "x-goog-api-key") if name in request.headers]
        if provider == "openai":
            assert str(request.url) == "https://api.openai.com/v1/responses"
            assert auth == ["authorization"] and request.headers["authorization"] == f"Bearer {KEY}"
            assert body["store"] is False and "previous_response_id" not in body
            assert body["instructions"] == BRIEFING and body["parallel_tool_calls"] is False
            assert body["tool_choice"] == "required" and body["include"] == ["reasoning.encrypted_content"]
            history = body["input"]
            blocks = history[0]["content"]
            assert blocks[0]["type"] == "input_text"
            images = []
            for block in blocks[1:]:
                assert block["type"] == "input_image" and block["image_url"].startswith("data:image/png;base64,")
                images.append(block["image_url"].split(",", 1)[1])
            if len(requests) == 2:
                assert history[1:] == [
                    thought,
                    observe,
                    {"type": "function_call_output", "call_id": "again", "output": blocks},
                ]
        elif provider == "anthropic":
            assert str(request.url) == "https://api.anthropic.com/v1/messages"
            assert auth == ["x-api-key"] and request.headers["x-api-key"] == KEY
            assert request.headers["anthropic-version"] == "2023-06-01"
            assert body["system"] == BRIEFING and body["max_tokens"] > 0
            assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
            history = body["messages"]
            blocks = history[0]["content"]
            assert blocks[0]["type"] == "text"
            images = []
            for block in blocks[1:]:
                assert block["type"] == "image" and block["source"]["type"] == "base64"
                assert block["source"]["media_type"] == "image/png"
                images.append(block["source"]["data"])
            if len(requests) == 2:
                assert history[1:] == [
                    {"role": "assistant", "content": [thought, observe]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "again", "content": blocks}]},
                ]
        else:
            assert str(request.url) == "https://generativelanguage.googleapis.com/v1/interactions"
            assert auth == ["x-goog-api-key"] and request.headers["x-goog-api-key"] == KEY
            assert body["store"] is False and body["system_instruction"] == BRIEFING
            assert body["generation_config"]["tool_choice"] == "validated" and "previous_interaction_id" not in body
            history = body["input"]
            blocks = history[0]["content"]
            assert blocks[0]["type"] == "text"
            images = []
            for block in blocks[1:]:
                assert block["type"] == "image" and block["mime_type"] == "image/png"
                images.append(block["data"])
            if len(requests) == 2:
                assert history[1:] == [
                    thought,
                    observe,
                    {"type": "function_result", "name": "observe", "call_id": "again", "result": blocks},
                ]
        if provider in ("openai", "anthropic"):
            assert all(tool["strict"] is True for tool in body["tools"])
        observe_tool, tool = body["tools"]
        assert "same snapshot" in observe_tool["description"]
        assert "ends this prediction" in tool["description"]
        schema = tool["input_schema" if provider == "anthropic" else "parameters"]
        assert schema["required"] == ["actions"] and schema["additionalProperties"] is False
        actions_schema = schema["properties"]["actions"]
        pose_schema = actions_schema["items"]
        assert "base_footprint" in actions_schema["description"]
        assert "[x, y, z, yaw]" in pose_schema["description"]
        assert actions_schema["type"] == pose_schema["type"] == "array"
        assert pose_schema["items"] == {"type": "number"}
        if provider == "anthropic":
            assert {"minItems", "maxItems"}.isdisjoint(actions_schema)
            assert {"minItems", "maxItems"}.isdisjoint(pose_schema)
        else:
            assert actions_schema["minItems"] == actions_schema["maxItems"] == 16
            assert pose_schema["minItems"] == pose_schema["maxItems"] == 4
        context = json.loads(blocks[0]["text"])
        assert context["goal_xy_m"][-1] == [16.0, 3.0] and len(images) == 4
        for i, image in enumerate(images):
            with Image.open(io.BytesIO(base64.b64decode(image))) as pixels:
                assert pixels.size == (416, 256) and pixels.getpixel((100, 100)) == (i * 40, 11, 55)
        if len(requests) == 1:
            assert len(history) == 1
            items = [thought, observe]
        else:
            items = [tool_call(provider, "step", "final", {"actions": actions})]
        return httpx.Response(200, json={**response(provider, items), "model": model + "-snapshot"})

    runtime = NavAgentRuntime(provider=provider, model=model, api_key=KEY, transport=httpx.MockTransport(endpoint))
    path, timing = plan(runtime)
    np.testing.assert_array_equal(path, actions)
    assert timing["provider"] == provider and timing["model"] == model
    assert timing["served_model"] == model + "-snapshot"
    assert timing["thinking_text"] == "check sidewalk width"
    assert "observe -> step" in timing["motion_text"]
    assert timing["cache_hit"] is False
    assert len(timing["query_hash"]) == 64
    assert len(timing["turn_ms"]) == timing["model_turns"] == len(requests) == 2
    assert all(elapsed > 0 for elapsed in timing["turn_ms"])
    assert sum(timing["turn_ms"]) <= timing["model_ms"] <= timing["total_ms"]


@pytest.mark.parametrize("provider", MODELS)
@pytest.mark.parametrize("invalid", ["parallel", "unknown", "invalid_arguments", "truncated"])
def test_incomplete_or_unsupported_calls_cannot_produce_waypoints(provider, invalid):
    call = tool_call(provider, "step", "bad", {"actions": [[0.0] * 4] * 16})
    items = [call]
    if invalid == "parallel":
        items.append(tool_call(provider, "observe", "extra", {}))
    elif invalid == "unknown":
        call["name"] = "other_tool"
    elif invalid == "invalid_arguments":
        field = "input" if provider == "anthropic" else "arguments"
        call[field] = "{bad-json" if provider == "openai" else []
    body = response(provider, items)
    if invalid == "truncated":
        if provider == "anthropic":
            body["stop_reason"] = "max_tokens"
        else:
            body["status"] = "incomplete"
    runtime = NavAgentRuntime(
        provider=provider,
        model=MODELS[provider],
        api_key=KEY,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body)),
    )
    with pytest.raises(ValueError):
        plan(runtime)


@pytest.mark.parametrize(
    "actions",
    [
        [[0.0] * 4] * 15,
        [[0.0] * 4] * 17,
        [[0.0] * 4] * 15 + [[0.0] * 3],
        [[0.0] * 4] * 15 + [[0.0] * 5],
    ],
)
def test_claude_wrong_array_lengths_rejected_by_mcp(actions):
    call = tool_call("anthropic", "step", "bad", {"actions": actions})
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=response("anthropic", [call])))
    runtime = NavAgentRuntime(provider="anthropic", model=MODELS["anthropic"], api_key=KEY, transport=transport)
    with pytest.raises(ValueError, match="MCP rejected"):
        plan(runtime)


def test_gpt_astra_alias_and_reasoning_effort_settings(monkeypatch):
    assert resolve_model("openai", "gpt-astra") == ("openai", "gpt-6.2-astra")
    assert resolve_model("openai", "GPT-ASTRA") == ("openai", "gpt-6.2-astra")
    assert resolve_model("openai", "astra") == ("openai", "gpt-6.2-astra")
    assert resolve_model("openai", "gpt-6.2-astra") == ("openai", "gpt-6.2-astra")

    monkeypatch.setenv("NAVAGENT_PROVIDER", "openai")
    monkeypatch.setenv("NAVAGENT_MODEL", "gpt-astra")
    monkeypatch.setenv("NAVAGENT_REASONING_EFFORT", "medium")
    provider, model = resolve_model()
    assert (provider, model) == ("openai", "gpt-6.2-astra")
    assert resolve_reasoning_effort(provider, model) == "medium"
    assert resolve_reasoning_effort(provider, model, "xhigh") == "xhigh"

    with pytest.raises(ValueError, match="does not support reasoning_effort='none'"):
        resolve_reasoning_effort("openai", "gpt-6.2-astra", "none")
    with pytest.raises(ValueError, match="Unsupported openai reasoning_effort"):
        resolve_reasoning_effort("openai", "gpt-6.2-astra", "turbo")
    with pytest.raises(ValueError, match="does not support reasoning_effort='minimal'"):
        resolve_reasoning_effort("gemini", "gemini-4-hydrogen", "minimal")
    assert resolve_reasoning_effort("gemini", "gemini-3-flash", "minimal") == "minimal"
    assert resolve_reasoning_effort("gemini", "gemini-4-hydrogen", "xhigh") == "xhigh"
    assert resolve_reasoning_effort("anthropic", "claude-sonnet-5-5", "max") == "max"
    with pytest.raises(ValueError, match="Unsupported anthropic reasoning_effort"):
        resolve_reasoning_effort("anthropic", "claude-sonnet-5-5", "none")
    with pytest.raises(ValueError, match="hosted providers"):
        resolve_reasoning_effort("memo", "installed MEMO checkpoint", "low")


@pytest.mark.parametrize(
    ("provider", "model", "effort_a", "effort_b"),
    [
        ("openai", "gpt-6.2-astra", "low", "high"),
        ("gemini", "gemini-4-hydrogen", "medium", "xhigh"),
        ("anthropic", "claude-sonnet-5-5", "low", "max"),
    ],
)
def test_provider_reasoning_effort_request_and_hash(provider, model, effort_a, effort_b):
    requests = []
    actions = [[i / 10, 0.0, 0.0, 0.0] for i in range(1, 17)]

    def endpoint(request):
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200,
            json={
                **response(provider, [tool_call(provider, "step", "move", {"actions": actions})]),
                "model": f"{model}-snapshot",
            },
        )

    rt_a = NavAgentRuntime(
        provider=provider,
        model=model,
        reasoning_effort=effort_a,
        api_key=KEY,
        transport=httpx.MockTransport(endpoint),
    )
    rt_b = NavAgentRuntime(
        provider=provider,
        model=model,
        reasoning_effort=effort_b,
        api_key=KEY,
        transport=httpx.MockTransport(endpoint),
    )

    _, timing_a = plan(rt_a)
    _, timing_b = plan(rt_b)

    assert requests[0]["model"] == model
    if provider == "openai":
        assert requests[0]["reasoning"] == {"effort": effort_a}
        assert requests[1]["reasoning"] == {"effort": effort_b}
    elif provider == "gemini":
        assert requests[0]["generation_config"]["thinking_level"] == effort_a
        assert requests[1]["generation_config"]["thinking_level"] == effort_b
    else:
        assert requests[0]["thinking"] == {"type": "adaptive"}
        assert requests[0]["output_config"] == {"effort": effort_a}
        assert requests[1]["thinking"] == {"type": "adaptive"}
        assert requests[1]["output_config"] == {"effort": effort_b}

    assert timing_a["reasoning_effort"] == effort_a
    assert timing_b["reasoning_effort"] == effort_b
    assert timing_a["query_hash"] != timing_b["query_hash"]
