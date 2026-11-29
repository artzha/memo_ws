"""Exercise the production HTTP server with the stock MEMO client and offline Gemini."""

from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import struct
import threading

import httpx
from memo_deployment.data_utils import check_model
from memo_deployment.edgellm_server import PolicyClient, encode_request
import numpy as np
import pytest

from navagent.credentials import key_path
from navagent.dashboard import DashboardHandler
from navagent.runtime import NavAgentRuntime
from navagent.server import PolicyServer


@contextmanager
def serve(google, *, api_key="test-only", log_path=None, cache=None):
    runtime = NavAgentRuntime(
        provider="gemini",
        model="gemini-4-hydrogen",
        api_key=api_key,
        transport=httpx.MockTransport(google),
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


def test_memo_policy_client_to_gemini_and_back():
    frames = [np.full((256, 416, 3), i, dtype=np.uint8) for i in range(4)]
    goal = np.column_stack((np.arange(-2, 3) * 8, [1, 2, 0, -1, -3]))
    past = np.arange(64).reshape(16, 4) / 8
    states = np.column_stack(([-3.015625, -1.984375, -1.015625, 0], np.zeros((4, 4))))
    waypoints = np.arange(64).reshape(16, 4) * 0.01

    def google(request):
        body = json.loads(request.content)
        content = body["input"][0]["content"]
        assert len(content) == 5
        snapshot = json.loads(content[0]["text"])
        assert snapshot["task"].startswith("Walk down the corridor")
        np.testing.assert_array_equal(snapshot["goal_xy_m"], goal)
        np.testing.assert_array_equal(snapshot["past_poses_xyz_m_yaw_rad"], past)
        assert snapshot["view_time_source"] == "measured"
        assert snapshot["view_offsets_s"] == states[:, 0].tolist()
        assert "frame_states_dt_s_xyz_m_yaw_rad" not in snapshot
        return httpx.Response(
            200,
            json={
                "status": "requires_action",
                "steps": [
                    {
                        "type": "function_call",
                        "name": "step",
                        "id": "predict",
                        "arguments": {"actions": waypoints.tolist()},
                    }
                ],
            },
        )

    with serve(google) as (_, client):
        health = client.health()
        assert health["ok"] and health["action_horizon"] == 16
        assert (health["provider"], health["model"]) == ("gemini", "gemini-4-hydrogen")
        assert (
            check_model(
                health,
                {
                    "state.horizon": 16,
                    "state.dt": 0.2,
                    "goal.points": 5,
                    "goal.spacing_m": 8,
                    "views.num_views": 4,
                    "views.mode": "time",
                    "views.period_s": 1,
                    "image_resolution": [256, 416],
                },
            )
            == []
        )
        path, timing = client.plan(frames, "Walk down the corridor", goal, past, frame_states=states)
        np.testing.assert_array_equal(path, waypoints)
        assert timing["round_trip_ms"] >= timing["server_ms"] >= timing["total_ms"] > 0
        assert timing["model_turns"] == 1 and len(timing["turn_ms"]) == 1
        assert (timing["provider"], timing["model"]) == (health["provider"], health["model"])
        assert "agent_trajectory" not in timing


def test_bad_wire_and_failed_model_responses_do_not_publish_a_plan():
    predictions = []

    def google(_request):
        predictions.append(True)
        return httpx.Response(429, json={"error": "test-only private provider error"})

    frame = np.zeros((256, 416, 3), dtype=np.uint8)
    goal = np.zeros((5, 2))
    past = np.zeros((16, 4))
    invalid_header = json.dumps({"shape": [0, 256, 416, 3]}).encode()
    with serve(google) as (server, client):
        for payload in (b"abc", b"\xff" * 4, struct.pack("<I", len(invalid_header)) + invalid_header):
            http = HTTPConnection("127.0.0.1", server.server_port, timeout=1)
            try:
                http.request("POST", "/plan", body=payload)
                response = http.getresponse()
                assert response.status == 400 and json.loads(response.read())["error"]
            finally:
                http.close()
        with server.planning:
            with pytest.raises(RuntimeError, match="already in flight"):
                client.plan([frame], "wait", goal, past)
        with pytest.raises(RuntimeError, match="NavAgent planning failed") as caught:
            client.plan([frame], "wait", goal, past)
        assert "private provider error" not in str(caught.value)
        assert predictions == [True] and client.health()["ok"]


@pytest.fixture
def dashboard():
    class GeminiDashboard(DashboardHandler):
        provider, model = "gemini", "gemini-4-hydrogen"

    with ThreadingHTTPServer(("127.0.0.1", 0), GeminiDashboard) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        try:
            with httpx.Client(base_url=origin, headers={"Origin": origin}, trust_env=False) as client:
                yield client
        finally:
            server.shutdown()
            thread.join(timeout=2)


def test_unconfigured_start_and_live_key_replacement(tmp_path, monkeypatch, capsys, dashboard):
    monkeypatch.setenv("ROS_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    used = []

    def google(request):
        used.append(request.headers["x-goog-api-key"])
        return httpx.Response(
            200,
            json={
                "status": "requires_action",
                "steps": [
                    {"type": "function_call", "name": "step", "id": "hold", "arguments": {"actions": [[0.0] * 4] * 16}}
                ],
            },
        )

    args = ([np.zeros((256, 416, 3), dtype=np.uint8)], "wait", np.zeros((5, 2)), np.zeros((16, 4)))
    with serve(google, api_key=None) as (server, client):
        assert client.health()["ok"] and not client.health()["key_configured"]
        identity = {"provider": "gemini", "model": "gemini-4-hydrogen"}
        assert dashboard.get("/navagent/profile").json() == identity
        assert dashboard.get("/navagent/api-key").json() == {**identity, "configured": False}
        response = httpx.post(f"http://127.0.0.1:{server.server_port}/plan", content=encode_request(*args))
        assert response.status_code == 503 and "dashboard" in response.json()["error"] and not used
        monkeypatch.setenv("GOOGLE_API_KEY", "fixture-env-fallback")
        assert client.health()["key_configured"]
        client.plan(*args)
        for key in ("fixture-key-initial", "fixture-key-replacement"):
            reply = dashboard.post("/navagent/api-key", json={"provider": "gemini", "api_key": key})
            assert reply.status_code == 200 and reply.json() == {**identity, "configured": True}
            assert dashboard.get("/navagent/api-key").json() == {**identity, "configured": True}
            client.plan(*args)
        assert used == ["fixture-env-fallback", "fixture-key-initial", "fixture-key-replacement"]
        health = json.dumps(client.health())
        key_path("gemini").chmod(0o644)
        assert not client.health()["key_configured"]
        with pytest.raises(RuntimeError, match="dashboard") as unreadable:
            client.plan(*args)
        assert len(used) == 3
        visible = health + str(unreadable.value) + capsys.readouterr().err
        assert all(value not in visible for value in used)
