"""Tests for token usage extraction, cost estimation, latency breakdown, and sim/deployment logging."""

from __future__ import annotations

from contextlib import contextmanager
import http.client
import json
import struct
import threading
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from navagent import settings, trials
from navagent.runtime import NavAgentRuntime
from navagent.sim_server import SimPolicyServer
from navagent.telemetry import (
    ModelPricing,
    estimate_cost_usd,
    load_pricing_overrides,
    lookup_pricing,
    zero_usage,
)
from navagent.trajectories import QueryCache
from navagent.vlm_plan_node import build_reason_json


SAMPLE_WAYPOINTS = [[i * 0.1, 0.02 * i, 0.0, 0.01 * i] for i in range(1, 17)]


def _sample_inputs():
    frames = [np.full((256, 416, 3), (i * 25, 30, 60), dtype=np.uint8) for i in range(2)]
    goal = np.array([[-16.0, 0.0], [-8.0, 0.0], [0.0, 0.0], [8.0, 0.5], [16.0, 1.0]])
    past = np.zeros((16, 4), dtype=np.float64)
    return frames, "Follow the sidewalk", goal, past


def _encode_plan_body(frames, task, goal, past) -> bytes:
    arr = np.ascontiguousarray(np.stack(frames).astype(np.uint8))
    header = json.dumps(
        {
            "task": task,
            "goal": goal.tolist(),
            "past": past.tolist(),
            "shape": list(arr.shape),
            "demo": None,
            "frame_states": None,
        }
    ).encode("utf-8")
    return struct.pack("<I", len(header)) + header + arr.tobytes()


@contextmanager
def _serve_sim(provider, model, handler, *, log_path=None, cache=None, prices=None):
    runtime = NavAgentRuntime(
        provider=provider,
        model=model,
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        cache=cache,
        prices=prices,
    )
    with SimPolicyServer(runtime, port=0, log_path=log_path) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=2)


def _http_json(port: int, method: str, path: str, body: bytes | None = None, content_type: str | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        headers = {"Content-Type": content_type} if (body is not None and content_type) else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def test_pricing_lookup_snapshot_stripping_and_env_override(monkeypatch):
    # Exact and snapshot-stripped default pricing.
    assert lookup_pricing("gemini-2.5-flash") == ModelPricing(0.30, 0.03, 2.50)
    assert lookup_pricing("gemini-2.5-flash-001") == ModelPricing(0.30, 0.03, 2.50)
    assert lookup_pricing("claude-sonnet-4-5-20250929") == ModelPricing(3.00, 0.30, 15.00, 3.75)
    assert lookup_pricing("unknown-frontier-model") is None

    # Env override via NAVAGENT_PRICING_JSON.
    monkeypatch.setenv("NAVAGENT_PRICING_JSON", json.dumps({"gemini-4-hydrogen": [1.0, 0.1, 4.0]}))
    table = load_pricing_overrides({"gpt-6.2-sol": {"input": 2.0, "cached_input": 0.2, "output": 8.0}})
    assert lookup_pricing("gemini-4-hydrogen-rev2", pricing=table) == ModelPricing(1.0, 0.1, 4.0)
    assert lookup_pricing("gpt-6.2-sol", pricing=table) == ModelPricing(2.0, 0.2, 8.0)

    # Cost calculation: 500k uncached + 500k cached + 250k output at (1.0, 0.1, 4.0) / 1M.
    usage = {"input_tokens": 1_000_000, "cached_tokens": 500_000, "output_tokens": 250_000}
    cost = estimate_cost_usd("gemini", "gemini-4-hydrogen", usage, pricing=table)
    assert cost == pytest.approx(0.5 + 0.05 + 1.0)
    assert estimate_cost_usd("gemini", "gemini-4-hydrogen", usage, pricing=table, cache_hit=True) == 0.0
    assert estimate_cost_usd("gemini", "unpriced-model", usage, pricing=table) is None


@pytest.mark.parametrize("provider", ["gemini", "openai", "anthropic"])
def test_multiturn_usage_cost_and_latency_telemetry(provider):
    model = {
        "gemini": "gemini-2.5-flash",
        "openai": "gpt-4o-mini",
        "anthropic": "claude-sonnet-4-5",
    }[provider]
    turn = 0

    def endpoint(_request):
        nonlocal turn
        turn += 1
        if provider == "gemini":
            if turn == 1:
                return httpx.Response(
                    200,
                    json={
                        "status": "requires_action",
                        "model": "gemini-2.5-flash-001",
                        "steps": [{"type": "function_call", "id": "c1", "name": "observe", "arguments": {}}],
                        "usage": {
                            "total_input_tokens": 1000,
                            "total_cached_tokens": 200,
                            "total_output_tokens": 50,
                            "total_thought_tokens": 100,
                            "total_tokens": 1150,
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "requires_action",
                    "model": "gemini-2.5-flash-001",
                    "steps": [
                        {
                            "type": "function_call",
                            "id": "c2",
                            "name": "step",
                            "arguments": {"actions": SAMPLE_WAYPOINTS},
                        }
                    ],
                    "usage": {
                        "total_input_tokens": 1500,
                        "total_cached_tokens": 1000,
                        "total_output_tokens": 120,
                        "total_thought_tokens": 80,
                        "total_tokens": 1700,
                    },
                },
            )
        if provider == "openai":
            if turn == 1:
                return httpx.Response(
                    200,
                    json={
                        "status": "completed",
                        "model": "gpt-4o-mini-2026-01-01",
                        "output": [
                            {
                                "type": "function_call",
                                "id": "fc_1",
                                "call_id": "c1",
                                "name": "observe",
                                "arguments": "{}",
                            }
                        ],
                        "usage": {
                            "input_tokens": 1000,
                            "input_tokens_details": {"cached_tokens": 200},
                            "output_tokens": 150,
                            "output_tokens_details": {"reasoning_tokens": 100},
                            "total_tokens": 1150,
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "model": "gpt-4o-mini-2026-01-01",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_2",
                            "call_id": "c2",
                            "name": "step",
                            "arguments": json.dumps({"actions": SAMPLE_WAYPOINTS}),
                        }
                    ],
                    "usage": {
                        "input_tokens": 1500,
                        "input_tokens_details": {"cached_tokens": 1000},
                        "output_tokens": 200,
                        "output_tokens_details": {"reasoning_tokens": 80},
                        "total_tokens": 1700,
                    },
                },
            )
        # anthropic: input_tokens is uncached only; total input = input + cache_read + cache_creation.
        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "stop_reason": "tool_use",
                    "model": "claude-sonnet-4-5-20250929",
                    "content": [{"type": "tool_use", "id": "c1", "name": "observe", "input": {}}],
                    "usage": {
                        "input_tokens": 800,
                        "cache_read_input_tokens": 200,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 150,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "stop_reason": "tool_use",
                "model": "claude-sonnet-4-5-20250929",
                "content": [
                    {"type": "tool_use", "id": "c2", "name": "step", "input": {"actions": SAMPLE_WAYPOINTS}}
                ],
                "usage": {
                    "input_tokens": 500,
                    "cache_read_input_tokens": 1000,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 200,
                },
            },
        )

    runtime = NavAgentRuntime(
        provider=provider,
        model=model,
        api_key="mock-key",
        transport=httpx.MockTransport(endpoint),
    )
    result = runtime.plan_with_trace(*_sample_inputs(), capture_trace=True)
    assert result.usage == {
        "input_tokens": 2500,
        "output_tokens": 350,
        "cached_tokens": 1200,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0 if provider == "anthropic" else 180,
        "total_tokens": 2850,
    }
    assert result.cost_usd is not None and result.cost_usd > 0.0
    assert result.timing["input_tokens"] == 2500
    assert result.timing["output_tokens"] == 350
    assert result.timing["cached_tokens"] == 1200
    assert result.timing["total_tokens"] == 2850
    assert result.timing["cost_usd"] == result.cost_usd
    assert len(result.timing["provider_turn_ms"]) == 2
    assert result.timing["provider_ms"] == pytest.approx(sum(result.timing["provider_turn_ms"]))
    assert result.trajectory is not None
    assert result.trajectory["usage"] == result.usage
    assert result.trajectory["cost_usd"] == pytest.approx(result.cost_usd)
    assert len(result.trajectory["turns"]) == 2
    assert result.trajectory["turns"][0]["usage"]["input_tokens"] == 1000


def test_sim_server_logs_telemetry_cache_hit_and_partial_failure(tmp_path):
    log_path = tmp_path / "sim_traj.jsonl"
    cache = QueryCache(tmp_path / "cache")
    call_count = 0

    def gemini(_request):
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json={
                "status": "requires_action",
                "model": "gemini-2.5-flash-001",
                "steps": [
                    {"type": "thought", "signature": "sig", "text": "Clear path ahead."},
                    {
                        "type": "function_call",
                        "id": "call-1",
                        "name": "step",
                        "arguments": {"actions": SAMPLE_WAYPOINTS},
                    },
                ],
                "usage": {
                    "total_input_tokens": 2000,
                    "total_cached_tokens": 0,
                    "total_output_tokens": 100,
                    "total_thought_tokens": 50,
                    "total_tokens": 2150,
                },
            },
        )

    body = _encode_plan_body(*_sample_inputs())
    with _serve_sim("gemini", "gemini-2.5-flash", gemini, log_path=log_path, cache=cache) as server:
        status, health = _http_json(server.server_port, "GET", "/health")
        assert status == 200
        assert health["trajectory_log"] == str(log_path)

        # Live plan call.
        status, reply1 = _http_json(server.server_port, "POST", "/plan", body, "application/octet-stream")
        assert status == 200
        assert reply1["timing"]["cache_hit"] is False
        assert reply1["timing"]["input_tokens"] == 2000
        assert reply1["timing"]["output_tokens"] == 150
        assert reply1["timing"]["reasoning_tokens"] == 50
        assert reply1["timing"]["total_tokens"] == 2150
        assert reply1["timing"]["cost_usd"] > 0.0
        assert reply1["timing"]["server_ms"] > 0.0

        # Second identical call hits cache: zero billed tokens & zero billed cost, original preserved.
        status, reply2 = _http_json(server.server_port, "POST", "/plan", body, "application/octet-stream")
        assert status == 200
        assert reply2["timing"]["cache_hit"] is True
        assert reply2["timing"]["usage"] == zero_usage()
        assert reply2["timing"]["cost_usd"] == 0.0
        assert reply2["timing"]["cached_usage"]["total_tokens"] == 2150
        assert reply2["timing"]["cached_cost_usd"] == pytest.approx(reply1["timing"]["cost_usd"])
        assert call_count == 1

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["usage"]["total_tokens"] == 2150
    assert lines[0]["cost_usd"] == pytest.approx(reply1["timing"]["cost_usd"])
    assert "server_ms" in lines[0]["latency_ms"]
    assert lines[1]["cache_hit"] is True
    assert lines[1]["cost_usd"] == 0.0

    # Partial failure logs elapsed_ms + spent tokens/cost from turn 1.
    fail_log = tmp_path / "fail.jsonl"
    turn = 0

    def fail_on_turn_2(_request):
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "status": "requires_action",
                    "model": "gemini-2.5-flash-001",
                    "steps": [{"type": "function_call", "id": "c1", "name": "observe", "arguments": {}}],
                    "usage": {
                        "total_input_tokens": 1200,
                        "total_output_tokens": 40,
                        "total_tokens": 1240,
                    },
                },
            )
        return httpx.Response(500, json={"error": "upstream"})

    with _serve_sim("gemini", "gemini-2.5-flash", fail_on_turn_2, log_path=fail_log) as server:
        status, _ = _http_json(server.server_port, "POST", "/plan", body, "application/octet-stream")
        assert status == 502

    fail_rec = json.loads(fail_log.read_text(encoding="utf-8").splitlines()[0])
    assert fail_rec["status"] == "error"
    assert fail_rec["elapsed_ms"] > 0.0
    assert fail_rec["usage"]["total_tokens"] == 1240
    assert fail_rec["cost_usd"] > 0.0


def test_deployment_reason_json_and_trial_metrics(monkeypatch):
    reason = json.loads(
        build_reason_json(
            {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "inference_ms": 312.5,
                "model_ms": 290.0,
                "provider_ms": 280.0,
                "input_tokens": 1000,
                "output_tokens": 120,
                "total_tokens": 1120,
                "cost_usd": 0.000222,
                "cache_hit": False,
                "query_hash": "b" * 64,
            }
        )
    )
    assert reason["provider_ms"] == 280.0
    assert reason["total_tokens"] == 1120
    assert reason["cost_usd"] == pytest.approx(0.000222)

    # active_policy surfaces trajectory_log and reasoning_effort from /health.
    answers = {
        settings.DASHBOARD_PORT: {"provider": "gemini", "model": "gemini-2.5-flash"},
        settings.POLICY_PORT: {
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "trajectory_log": "/tmp/run.jsonl",
            "reasoning_effort": "low",
        },
    }
    monkeypatch.setattr(trials, "local_json", lambda port, path: answers[port])
    pol = trials.active_policy(False)
    assert pol["trajectory_log"] == "/tmp/run.jsonl"
    assert pol["reasoning_effort"] == "low"

    # _update_status_metrics aggregates latency, tokens, cost, and cache hits.
    metrics = trials._BagMetrics()
    manifest = {"provider": "gemini", "model": "gemini-2.5-flash"}
    msg1 = SimpleNamespace(
        data=json.dumps(
            {
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "inference_ms": 200.0,
                "model_ms": 180.0,
                "cache_hit": False,
                "input_tokens": 1000,
                "output_tokens": 100,
                "reasoning_tokens": 40,
                "total_tokens": 1100,
                "cost_usd": 0.00055,
            }
        )
    )
    msg2 = SimpleNamespace(
        data=json.dumps(
            {
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "inference_ms": 400.0,
                "model_ms": 10.0,
                "cache_hit": True,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            }
        )
    )
    trials._update_status_metrics(metrics, msg1, manifest, "trial")
    trials._update_status_metrics(metrics, msg2, manifest, "trial")
    assert metrics.plans == 2
    assert metrics.live_plans == 1
    assert metrics.cache_hits == 1
    assert metrics.input_tokens == 1000
    assert metrics.output_tokens == 100
    assert metrics.reasoning_tokens == 40
    assert metrics.total_tokens == 1100
    assert metrics.cost_usd == pytest.approx(0.00055)
    assert trials._percentile(metrics.latencies, 95.0) == pytest.approx(390.0)
