"""Exercise the core NavAgentRuntime and local MCP observe/step session."""

import asyncio
import base64
import io
import json

import httpx
import numpy as np
from PIL import Image
import pytest

from navagent.runtime import NavAgentRuntime


def inputs(count=4):
    views = [np.full((256, 416, 3), (i, 20, 80), np.uint8) for i in range(count)]
    goal = np.array([[-16, 3], [-8, 1], [0, 0], [8, 1], [16, 2]], dtype=float)
    return views, "Follow the path\nPreference: keep left", goal, np.zeros((16, 4))


def step(waypoints):
    return {"type": "function_call", "name": "step", "id": "submit", "arguments": {"actions": waypoints}}


def runtime(handler, **kwargs):
    return NavAgentRuntime(
        provider="gemini",
        model="gemini-4-hydrogen",
        api_key="offline-test",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


@pytest.mark.parametrize("count", [1, 4])
def test_actual_mcp_observe_then_step(count):
    signed_thought = {"type": "thought", "signature": "preserve-verbatim"}
    repeat = {"type": "function_call", "name": "observe", "id": "see-again", "arguments": {}}
    expected = [[n / 10, 0.1, -0.01, n / 20] for n in range(1, 17)]
    seen = []

    def google(request):
        assert request.url.path == "/v1/interactions"
        assert request.headers["x-goog-api-key"] == "offline-test"
        body = json.loads(request.content)
        seen.append(body)
        assert body["store"] is False and body["model"] == "gemini-4-hydrogen"
        assert body["generation_config"]["thinking_level"] == "low"
        assert [tool["name"] for tool in body["tools"]] == ["observe", "step"]
        content = body["input"][0]["content"]
        assert len(content) == 1 + count
        snapshot = json.loads(content[0]["text"])
        assert snapshot["task"].index("follow the route through") < snapshot["task"].index("Preference:")
        assert snapshot["goal_xy_m"][2] == [0.0, 0.0]
        assert len(snapshot["past_poses_xyz_m_yaw_rad"]) == 16
        assert snapshot["view_time_source"].startswith("nominal")
        assert snapshot["view_offsets_s"] == list(range(1 - count, 1))
        assert "frame_states_dt_s_xyz_m_yaw_rad" not in snapshot
        for i, frame in enumerate(content[1:]):
            pixels = Image.open(io.BytesIO(base64.b64decode(frame["data"])))
            assert pixels.size == (416, 256) and pixels.getpixel((0, 0)) == (i, 20, 80)
        if len(seen) == 1:
            return httpx.Response(200, json={"status": "requires_action", "steps": [signed_thought, repeat]})
        assert body["input"][1:3] == [signed_thought, repeat]
        assert body["input"][3] == {
            "type": "function_result",
            "name": "observe",
            "call_id": "see-again",
            "result": content,
        }
        return httpx.Response(200, json={"status": "requires_action", "steps": [step(expected)]})

    path, timing = runtime(google).plan(*inputs(count))
    np.testing.assert_array_equal(path, expected)
    assert timing["model_turns"] == 2 and timing["total_ms"] > 0
    assert "agent_trajectory" not in timing


def test_stationary_plan_and_optional_frame_states():
    requests = []

    def google(request):
        body = json.loads(request.content)
        requests.append(body)
        content = body["input"][0]["content"]
        snapshot = json.loads(content[0]["text"])
        assert snapshot["frame_states_dt_s_xyz_m_yaw_rad"] == [[0.0] * 5]
        assert snapshot["view_offsets_s"] == [0.0] and snapshot["view_time_source"] == "measured"
        return httpx.Response(200, json={"status": "requires_action", "steps": [step([[0.0] * 4] * 16)]})

    model = runtime(google, include_frame_states=True)
    with pytest.raises(ValueError, match="frame_states"):
        model.plan(*inputs(1))
    for _ in range(2):
        path, _ = model.plan(*inputs(1), frame_states=np.zeros((1, 5)))
        assert not path.any()
    assert all(len(body["input"]) == 1 for body in requests)


@pytest.mark.parametrize(
    "invalid",
    [
        [step([[0.0] * 4] * 15)],
        [step([[True, 1, 0, 0]] * 16)],
        [step([[0, 0, "0", 0]] * 16)],
        [step([[0, 0, 1]] * 16)],
        [step([[0] * 4] * 16)] * 2,
        [{"type": "model_output", "content": [{"type": "text", "text": "done"}]}],
        [{"type": "function_call", "name": "cmd_vel", "id": "bad", "arguments": {}}],
    ],
)
def test_invalid_model_output_cannot_produce_a_plan(invalid):
    model = runtime(lambda _: httpx.Response(200, json={"status": "requires_action", "steps": invalid}))
    with pytest.raises(ValueError):
        model.plan(*inputs(1))


def test_time_and_turn_limits():
    async def delayed(_request):
        await asyncio.sleep(10)
        raise AssertionError("late response")

    with pytest.raises(TimeoutError):
        runtime(delayed, timeout_s=0.1).plan(*inputs(1))
    repeat = {"type": "function_call", "name": "observe", "id": "again", "arguments": {}}
    with pytest.raises(ValueError, match="budget"):
        runtime(
            lambda _: httpx.Response(200, json={"status": "requires_action", "steps": [repeat]}),
            max_turns=1,
        ).plan(*inputs(1))


def test_errors_and_invalid_inputs_do_not_make_a_plan():
    model = runtime(lambda _: httpx.Response(429))
    with pytest.raises(httpx.HTTPStatusError):
        model.plan(*inputs(1))
    views, task, goal, past = inputs(1)
    for wrong_args in (
        ([], task, goal, past),
        (views, task, np.ones((5, 2)), past),
        (views, task, goal, np.full_like(past, np.nan)),
        ([np.zeros((416, 256, 3), dtype=np.uint8)], task, goal, past),
    ):
        with pytest.raises(ValueError):
            model.plan(*wrong_args)
