"""End-to-end offline closed-loop integration test: NavAgent PolicyServer <-> memo_sim MemoController."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import threading

import httpx
import numpy as np
import pytest

from navagent.runtime import NavAgentRuntime
from navagent.sim_server import SimPolicyServer
from navagent.trajectories import QueryCache


def _import_memo_sim():
    root = Path(__file__).resolve().parents[3]
    memo_root = root / "src" / "memo"
    for path in (memo_root, memo_root / "tests" / "sim"):
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
    pytest.importorskip("torch")
    from memo_sim.controllers.memo import MemoController
    from memo_sim.policy.http_planner import HttpPolicyPlanner
    from test_memo_controller import UnicycleEnv, straight_route

    class VelocityUnicycleEnv(UnicycleEnv):
        def __init__(self, xy=(0.0, 0.0), yaw=0.0, camera=True):
            self.vx = 0.0
            self.wz = 0.0
            super().__init__(xy=xy, yaw=yaw, camera=camera)

        def obs(self):
            out = super().obs()
            out["policy"][0, 5] = self.vx
            out["policy"][0, 10] = self.wz
            return out

        def step(self, command):
            self.vx, _, self.wz = command[0].tolist()
            return super().step(command)

    return MemoController, HttpPolicyPlanner, VelocityUnicycleEnv, straight_route


def test_closed_loop_navagent_policy_server_drives_memo_sim_route(tmp_path):
    MemoController, HttpPolicyPlanner, VelocityUnicycleEnv, straight_route = _import_memo_sim()

    provider_calls = 0

    def mock_gemini(request: httpx.Request) -> httpx.Response:
        nonlocal provider_calls
        provider_calls += 1
        body = json.loads(request.content)
        parts = body["input"][0]["content"]
        snapshot = json.loads(parts[0]["text"])
        assert "Preference: Keep right." in snapshot["task"]
        assert "follow the route through" in snapshot["task"]
        assert snapshot["view_time_source"] == "measured"
        assert snapshot["view_offsets_s"][-1] == pytest.approx(0.0)

        goal = np.asarray(snapshot["goal_xy_m"], dtype=np.float64)
        ahead = goal[3]  # +8 m route point in current base_footprint
        norm = max(float(np.linalg.norm(ahead)), 1e-9)
        u = ahead / norm
        d = 0.16 * np.arange(1, 17)[:, None]  # 2.56 m forward trajectory
        yaw = math.atan2(u[1], u[0])
        waypoints = np.column_stack([d * u, np.zeros(16), np.full(16, yaw)])
        return httpx.Response(
            200,
            json={
                "status": "requires_action",
                "model": "gemini-4-hydrogen-sim",
                "steps": [
                    {"type": "thought", "text": f"Call {provider_calls}: clear sidewalk, heading toward route."},
                    {
                        "type": "function_call",
                        "name": "step",
                        "id": f"call_{provider_calls}",
                        "arguments": {"actions": waypoints.tolist()},
                    },
                ],
            },
        )

    cache = QueryCache(tmp_path / "cache")
    log_path = tmp_path / "navagent.jsonl"
    runtime = NavAgentRuntime(
        provider="gemini",
        model="gemini-4-hydrogen",
        api_key="test-only-key",
        transport=httpx.MockTransport(mock_gemini),
        cache=cache,
    )

    with SimPolicyServer(runtime, port=0, log_path=log_path) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        planner = HttpPolicyPlanner(
            host="127.0.0.1",
            port=server.server_port,
            task="go to the next waypoint",
            preference="Keep right.",
            image_hw=(256, 416),
            replan_gate={
                "enabled": True,
                "replan_dist_m": 0.4,
                "max_plan_age_s": 20.0,
                "min_replan_interval_s": 1.0,
                "require_standstill": True,
                "max_speed_mps": 0.15,
                "max_omega_rps": 0.25,
                "standstill_timeout_s": 3.0,
                "suppress_while_human": True,
            },
        )
        try:
            env = VelocityUnicycleEnv()
            # Match NavAgent's required 256x416 RGB camera resolution.
            import torch

            env.frame = torch.zeros(1, 256, 416, 4, dtype=torch.uint8)
            env.scene["head_camera"].data.output["rgb"] = env.frame

            controller = MemoController(start_after_s=0.0, log_dir=str(tmp_path / "sim_runs"))
            controller.planner = planner
            controller.set_route(straight_route(8.0))
            controller.bind(env)
            controller.reset()

            obs = env.obs()
            for _ in range(2000):  # up to 40 s sim time
                if not controller.running:
                    break
                obs = env.step(controller.act(obs))

            assert controller.status == "reached the end"
            assert env.x == pytest.approx(8.0, abs=0.6)
            assert abs(env.y) < 0.1
            # Replan gate kept API calls to ~3-5 instead of hundreds.
            assert 2 <= provider_calls <= 6

            # Replay from identical initial state hits the SHA-256 query cache (0 new remote calls).
            calls_before_replay = provider_calls
            env2 = VelocityUnicycleEnv()
            env2.frame = torch.zeros(1, 256, 416, 4, dtype=torch.uint8)
            env2.scene["head_camera"].data.output["rgb"] = env2.frame
            controller.bind(env2)
            controller.reset()
            obs2 = env2.obs()
            for _ in range(2000):
                if not controller.running:
                    break
                obs2 = env2.step(controller.act(obs2))

            assert controller.status == "reached the end"
            assert provider_calls == calls_before_replay
            controller.close()
        finally:
            server.shutdown()
            thread.join(timeout=2)

    # Confirm trajectory JSONL contains both mission_reset boundaries and ok plan records.
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert any(r.get("event") == "mission_reset" for r in rows)
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    assert len(ok_rows) >= 2 * calls_before_replay
    assert any(r.get("cache_hit") is True for r in ok_rows)
    assert all("clear sidewalk" in r.get("thinking_text", "") for r in ok_rows)
