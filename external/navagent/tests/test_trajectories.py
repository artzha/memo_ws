"""Test JSONL trajectory logging, SHA-256 query caching, and HTTP payload stripping."""

from contextlib import contextmanager
import json
import logging
import threading

import httpx
from memo_deployment.edgellm_server import PolicyClient
import numpy as np
import pytest

from navagent.runtime import NavAgentRuntime
from navagent.server import PolicyServer
from navagent.trajectories import QueryCache, TrajectoryLogger


SAMPLE_WAYPOINTS = [[i * 0.1, 0.02 * i, 0.0, 0.01 * i] for i in range(1, 17)]


def sample_inputs():
    frames = [np.full((256, 416, 3), (i * 25, 30, 60), dtype=np.uint8) for i in range(2)]
    goal = np.array([[-16.0, 0.0], [-8.0, 0.0], [0.0, 0.0], [8.0, 0.5], [16.0, 1.0]])
    past = np.zeros((16, 4), dtype=np.float64)
    return frames, "Follow the sidewalk", goal, past


@contextmanager
def serve(provider, model, handler, *, api_key="secret-key-never-log", log_path=None, cache=None):
    runtime = NavAgentRuntime(
        provider=provider,
        model=model,
        api_key=api_key,
        transport=httpx.MockTransport(handler),
        cache=cache,
    )
    with PolicyServer(runtime, port=0, log_path=log_path) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        client = PolicyClient(port=server.server_port)
        try:
            yield server, client
        finally:
            client.close()
            server.shutdown()
            thread.join(timeout=2)


def test_jsonl_logs_full_trace_while_http_strips_base64_trajectory(tmp_path):
    log_path = tmp_path / "trajectories" / "run.jsonl"

    def google(_request):
        return httpx.Response(
            200,
            json={
                "status": "requires_action",
                "model": "gemini-4-hydrogen-rev2",
                "steps": [
                    {"type": "thought", "signature": "sig-1", "text": "Sidewalk ahead is clear."},
                    {
                        "type": "function_call",
                        "id": "call-1",
                        "name": "step",
                        "arguments": {"actions": SAMPLE_WAYPOINTS},
                    },
                ],
            },
        )

    with serve("gemini", "gemini-4-hydrogen", google, log_path=log_path) as (_, client):
        waypoints, timing = client.plan(*sample_inputs())

    np.testing.assert_allclose(waypoints, SAMPLE_WAYPOINTS)
    # HTTP timing must remain lightweight (no raw agent_trajectory or base64 PNGs).
    assert "agent_trajectory" not in timing
    assert timing["thinking_text"] == "Sidewalk ahead is clear."
    assert "step: 16 poses" in timing["motion_text"]
    assert timing["cache_hit"] is False
    assert len(timing["query_hash"]) == 64

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "secret-key-never-log" not in lines[0]
    record = json.loads(lines[0])
    assert record["status"] == "ok"
    assert record["provider"] == "gemini"
    assert record["served_model"] == "gemini-4-hydrogen-rev2"
    assert record["thinking_text"] == "Sidewalk ahead is clear."
    assert record["cache_hit"] is False
    assert record["query_hash"] == timing["query_hash"]
    traj = record["agent_trajectory"]
    assert traj["request_config"]["generation_config"]["thinking_level"] == "low"
    assert len(traj["initial_input"][0]["content"]) == 3  # 1 text + 2 PNG views
    assert len(traj["turns"]) == 1
    assert traj["turns"][0]["thinking"] == ["Sidewalk ahead is clear."]


def test_sha256_query_cache_hits_offline_without_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_WORKSPACE", str(tmp_path))
    for env in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(env, raising=False)

    cache = QueryCache(tmp_path / "cache")
    log_path = tmp_path / "run.jsonl"
    api_calls = 0

    def openai(_request):
        nonlocal api_calls
        api_calls += 1
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "model": "gpt-6.2-sol-2026",
                "output": [
                    {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [{"type": "summary_text", "text": "Veer slightly left around pole."}],
                    },
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "step",
                        "arguments": json.dumps({"actions": SAMPLE_WAYPOINTS}),
                    },
                ],
            },
        )

    # First call populates the SHA-256 cache.
    with serve("openai", "gpt-6.2-sol", openai, api_key="live-key", log_path=log_path, cache=cache) as (_, client):
        first_wp, first_timing = client.plan(*sample_inputs())
    assert api_calls == 1
    assert first_timing["cache_hit"] is False
    assert first_timing["thinking_text"] == "Veer slightly left around pole."

    # Second call with api_key=None and failing transport hits local cache with zero remote calls.
    def fail_if_called(_request):
        raise AssertionError("Remote API should not be called on a cache hit")

    with serve("openai", "gpt-6.2-sol", fail_if_called, api_key=None, log_path=log_path, cache=cache) as (_, client):
        assert client.health()["cache_enabled"] is True
        cached_wp, cached_timing = client.plan(*sample_inputs())

    np.testing.assert_allclose(cached_wp, first_wp)
    assert cached_timing["cache_hit"] is True
    assert cached_timing["query_hash"] == first_timing["query_hash"]
    assert cached_timing["thinking_text"] == "Veer slightly left around pole."
    assert cached_timing["served_model"] == "gpt-6.2-sol-2026"
    assert api_calls == 1

    # Corrupted cache file is safely ignored (returns None).
    entry_file = cache.entry_path(first_timing["query_hash"])
    entry_file.write_text("{corrupt", encoding="utf-8")
    assert cache.lookup(first_timing["query_hash"]) is None


def test_partial_turns_logged_on_multiturn_failure(tmp_path):
    log_path = tmp_path / "fail.jsonl"
    turn_counter = 0

    def anthropic(_request):
        nonlocal turn_counter
        turn_counter += 1
        if turn_counter == 1:
            return httpx.Response(
                200,
                json={
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "thinking", "thinking": "Re-checking snapshot."},
                        {"type": "tool_use", "id": "tu_1", "name": "observe", "input": {}},
                    ],
                },
            )
        return httpx.Response(500, json={"error": "upstream failure"})

    with serve("anthropic", "claude-sonnet-5-5", anthropic, log_path=log_path) as (_, client):
        with pytest.raises(RuntimeError, match="NavAgent planning failed"):
            client.plan(*sample_inputs())

    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert record["status"] == "error"
    assert record["error_type"] == "HTTPStatusError"
    assert len(record["agent_trajectory"]["turns"]) == 1
    assert record["agent_trajectory"]["turns"][0]["tool_call"]["name"] == "observe"
    assert record["agent_trajectory"]["request_config"]["max_tokens"] == 4096


def test_disabled_logger_and_oserror_warning(tmp_path, monkeypatch):
    from navagent import trajectories

    disabled = TrajectoryLogger(None)
    assert not disabled.enabled
    disabled.log_failure(
        status="error",
        error_type="RuntimeError",
        provider="gemini",
        model="gemini-4-hydrogen",
        task="wait",
        goal_xy=[[0.0, 0.0]] * 5,
        past_poses=[[0.0] * 4] * 16,
    )

    warnings: list[str] = []
    monkeypatch.setattr(
        trajectories.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args if args else msg),
    )

    # Point log_path at an existing directory so open("a") raises OSError (IsADirectoryError).
    bad_path = tmp_path / "is_a_dir"
    bad_path.mkdir()
    failing = TrajectoryLogger(bad_path)
    failing.log_failure(
        status="error",
        error_type="RuntimeError",
        provider="gemini",
        model="gemini-4-hydrogen",
        task="wait",
        goal_xy=[[0.0, 0.0]] * 5,
        past_poses=[[0.0] * 4] * 16,
    )
    assert any("Failed to append trajectory log" in msg for msg in warnings)
