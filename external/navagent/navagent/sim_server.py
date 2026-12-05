"""Standalone loopback HTTP policy server for closed-loop simulation in ``memo_sim``.

Runs on the host (no ROS 2 or ``memo_deployment`` dependency required) so the Isaac Sim /
Isaac Lab research container can reach NavAgent over ``127.0.0.1`` via ``--network host``
while provider API keys remain strictly on the host.

Endpoints:
- ``GET /health``: model/view contract and readiness (advertises ``mission_reset: true``).
- ``POST /plan``: binary MEMO wire request (4-byte LE header length + JSON + raw uint8 RGB).
- ``POST /reset``: records a mission-reset boundary marker in the JSONL trajectory log.
- ``POST /api-key``: optional in-memory API key update over loopback.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import signal
import struct
import threading
import time
from typing import Any

import numpy as np

from .runtime import APIKeyUnavailable, NavAgentRuntime
from .settings import DEFAULT_POLICY_TIMEOUT_S, POLICY_PORT, resolve_model, resolve_reasoning_effort
from .trajectories import QueryCache, TrajectoryLogger, default_trajectory_log_path


logger = logging.getLogger(__name__)

MAX_PLAN_REQUEST_BYTES: int = 2 * 1024 * 1024
MAX_JSON_REQUEST_BYTES: int = 4096


class BadRequestError(ValueError):
    """Raised when an incoming simulation ``/plan`` wire payload is malformed."""


def sim_model_info(runtime: NavAgentRuntime) -> dict[str, Any]:
    """Build the ``/health`` model contract expected by ``memo_sim.policy.HttpPolicyPlanner``."""
    return {
        "max_views": runtime.max_views,
        "state_horizon": runtime.state_horizon,
        "dt": runtime.dt,
        "goal_points": runtime.goal_points,
        "goal_spacing_m": runtime.goal_spacing_m,
        "views": runtime.views,
        "image_resolution": list(runtime.image_resolution),
        "include_frame_states": runtime.include_frame_states,
        "route_in_language": runtime.route_in_language,
        "route_history": getattr(runtime, "route_history", None),
    }


def decode_sim_request(headers: Any, rfile: Any, policy: NavAgentRuntime) -> tuple[Any, ...]:
    """Read, validate, and decode a binary MEMO ``/plan`` payload without ``memo_deployment``."""
    try:
        size = int(headers.get("Content-Length", "0"))
        if not 4 <= size <= MAX_PLAN_REQUEST_BYTES:
            raise BadRequestError("invalid MEMO policy request length")
        body = rfile.read(size)
        if len(body) != size:
            raise BadRequestError("truncated MEMO policy request")
        (header_size,) = struct.unpack_from("<I", body)
        if not 0 < header_size <= len(body) - 4:
            raise BadRequestError("invalid MEMO policy header length")
        header = json.loads(body[4 : 4 + header_size])
        shape = header["shape"]
        if (
            not isinstance(shape, list)
            or len(shape) != 4
            or any(type(dim) is not int for dim in shape)
            or not 1 <= shape[0] <= policy.max_views
            or shape[1:] != [*policy.image_resolution, 3]
        ):
            raise BadRequestError("invalid RGB view shape for this policy")
        frames = np.frombuffer(body, np.uint8, offset=4 + header_size).reshape(shape)
        views = list(frames)
        task = header["task"]
        goal = np.asarray(header["goal"], np.float32)
        past = np.asarray(header["past"], np.float32)
        demo = header.get("demo")
        states = None if header.get("frame_states") is None else np.asarray(header["frame_states"], np.float32)
        return views, task, goal, past, demo, states
    except BadRequestError:
        raise
    except (ValueError, KeyError, TypeError, OverflowError, struct.error) as exc:
        raise BadRequestError("invalid MEMO policy request") from exc


class SimPolicyServer(ThreadingHTTPServer):
    """Loopback HTTP server bridging ``memo_sim``'s ``HttpPolicyPlanner`` to ``NavAgentRuntime``."""

    daemon_threads = True

    def __init__(
        self,
        runtime: NavAgentRuntime,
        port: int = POLICY_PORT,
        log_path: str | Path | None = None,
    ) -> None:
        self.runtime = runtime
        self.planning = threading.Lock()
        self.trajectory_logger = TrajectoryLogger(log_path)
        self.log_path = self.trajectory_logger.log_path
        super().__init__(("127.0.0.1", port), SimPolicyHandler)


class SimPolicyHandler(BaseHTTPRequestHandler):
    """HTTP handler exposing ``GET /health``, ``POST /plan``, ``POST /reset``, and ``POST /api-key``."""

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    server: SimPolicyServer

    def log_message(self, format: str, *args: Any) -> None:
        if getattr(self, "path", "").startswith("/api-key"):
            return
        super().log_message(format, *args)

    def reply(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/health":
            self.reply(404, {"error": "unknown endpoint"})
            return
        policy = self.server.runtime
        payload: dict[str, Any] = {
            **sim_model_info(policy),
            "ok": True,
            "provider": policy.provider,
            "model": policy.model,
            "key_configured": policy.key_configured,
            "cache_enabled": policy.cache is not None,
            "vlm_backend": policy.provider,
            "action_horizon": policy.action_horizon,
            "demo": None,
            "demo_codes": [],
            "memory_enabled": False,
            "mission_reset": True,
        }
        if policy.reasoning_effort is not None:
            payload["reasoning_effort"] = policy.reasoning_effort
        if self.server.log_path is not None:
            payload["trajectory_log"] = str(self.server.log_path)
        self.reply(200, payload)

    def _read_json_object(self, *, allow_empty: bool) -> dict[str, Any]:
        size = int(self.headers.get("Content-Length", "0"))
        min_size = 0 if allow_empty else 2
        if not min_size <= size <= MAX_JSON_REQUEST_BYTES:
            raise ValueError("invalid JSON payload length")
        if size == 0:
            return {}
        raw = self.rfile.read(size)
        if len(raw) != size:
            raise ValueError("truncated JSON payload")
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON payload must be an object")
        return payload

    def _handle_set_api_key(self) -> None:
        """Accept an in-memory API key update over loopback (never written to disk)."""
        try:
            payload = self._read_json_object(allow_empty=False)
            if payload.keys() != {"provider", "api_key"}:
                raise ValueError("unexpected key payload")
            policy = self.server.runtime
            if payload["provider"] != policy.provider:
                self.reply(409, {"error": "The active provider changed. Reload the dashboard."})
                return
            policy.set_api_key(payload["api_key"])
        except (ValueError, UnicodeDecodeError, RecursionError):
            self.reply(400, {"error": "Enter a single-line API key without spaces."})
            return
        self.reply(200, {"provider": policy.provider, "model": policy.model, "configured": True})

    def _handle_reset(self) -> None:
        """Record a mission-reset boundary marker in the JSONL trajectory log."""
        try:
            payload = self._read_json_object(allow_empty=True)
        except (ValueError, UnicodeDecodeError, RecursionError):
            self.reply(400, {"error": "Invalid reset payload"})
            return
        policy = self.server.runtime
        self.server.trajectory_logger.log_reset(
            provider=policy.provider,
            model=policy.model,
            metadata=payload or None,
        )
        self.reply(200, {"ok": True})

    def do_POST(self) -> None:
        if self.path == "/api-key":
            self._handle_set_api_key()
            return
        if self.path == "/reset":
            self._handle_reset()
            return
        if self.path != "/plan":
            self.close_connection = True
            self.reply(404, {"error": "unknown endpoint"})
            return

        started = time.perf_counter()
        policy = self.server.runtime
        try:
            views, task, goal, past, demo, states = decode_sim_request(
                self.headers,
                self.rfile,
                policy,
            )
        except BadRequestError:
            self.close_connection = True
            self.reply(400, {"error": "Invalid MEMO policy request"})
            return

        if not self.server.planning.acquire(blocking=False):
            self.reply(409, {"error": "a planning request is already in flight"})
            return

        partial_traces: list[dict[str, Any]] = []
        try:
            result = policy.plan_with_trace(
                views,
                task,
                goal,
                past,
                demo=demo,
                frame_states=states,
                capture_trace=self.server.trajectory_logger.enabled,
                trace_sink=partial_traces,
            )
        except APIKeyUnavailable:
            self.reply(
                503,
                {"error": f"Configure the {policy.provider} API key in the host environment"},
            )
            return
        except ValueError as exc:
            self.server.trajectory_logger.log_failure(
                status="validation_error",
                error_type=type(exc).__name__,
                provider=policy.provider,
                model=policy.model,
                task=task,
                goal_xy=goal,
                past_poses=past,
                frame_states=states,
                partial_trajectory=partial_traces[-1] if partial_traces else None,
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
            self.reply(422, {"error": "NavAgent observation or model response failed validation"})
            return
        except Exception as exc:
            self.server.trajectory_logger.log_failure(
                status="error",
                error_type=type(exc).__name__,
                provider=policy.provider,
                model=policy.model,
                task=task,
                goal_xy=goal,
                past_poses=past,
                frame_states=states,
                partial_trajectory=partial_traces[-1] if partial_traces else None,
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
            self.log_error("sim policy request failed (%s)", type(exc).__name__)
            self.reply(502, {"error": f"NavAgent planning failed ({type(exc).__name__})"})
            return
        finally:
            self.server.planning.release()

        timing = {**result.timing, "server_ms": (time.perf_counter() - started) * 1000}
        self.server.trajectory_logger.log_success(
            provider=policy.provider,
            model=policy.model,
            task=task,
            goal_xy=goal,
            past_poses=past,
            frame_states=states,
            waypoints=result.waypoints,
            timing=timing,
            thinking_text=result.thinking_text,
            motion_text=result.motion_text,
            query_hash=result.query_hash,
            cache_hit=result.cache_hit,
            trajectory=result.trajectory,
            usage=result.usage,
            cost_usd=result.cost_usd,
        )
        self.reply(200, {"waypoints": result.waypoints.tolist(), "timing": timing})


def _env_default_timeout() -> float:
    raw = os.environ.get("NAVAGENT_TIMEOUT_S")
    if not raw:
        return DEFAULT_POLICY_TIMEOUT_S
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_POLICY_TIMEOUT_S


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=POLICY_PORT)
    parser.add_argument(
        "--timeout",
        type=float,
        default=_env_default_timeout(),
        help="planning deadline in seconds (default: NAVAGENT_TIMEOUT_S or 60.0)",
    )
    parser.add_argument("--provider", help="hosted provider (overrides NAVAGENT_PROVIDER)")
    parser.add_argument("--model", help="provider model ID or alias (overrides NAVAGENT_MODEL)")
    parser.add_argument(
        "--reasoning-effort",
        help="provider reasoning/thinking effort (overrides NAVAGENT_REASONING_EFFORT)",
    )
    parser.add_argument(
        "--trajectory-log",
        help="JSONL path for logging raw VLM queries (default under data/navagent/trajectories/)",
    )
    parser.add_argument(
        "--no-trajectory-log",
        action="store_true",
        help="disable local JSONL trajectory logging",
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("NAVAGENT_CACHE_DIR") or None,
        help="optional directory for SHA-256 content-addressed VLM response caching",
    )
    args = parser.parse_args()
    try:
        provider, model = resolve_model(args.provider, args.model)
        if provider == "memo":
            parser.error("Use memo_sim's native policy presets (e.g. policy=ragdiff_nomem) for MEMO checkpoints")
        reasoning_effort = resolve_reasoning_effort(provider, model, args.reasoning_effort)
        cache = QueryCache(args.cache_dir) if args.cache_dir else None
        runtime = NavAgentRuntime(
            provider=provider,
            model=model,
            timeout_s=args.timeout,
            cache=cache,
            reasoning_effort=reasoning_effort,
        )
    except ValueError as exc:
        parser.error(str(exc))

    log_path: str | Path | None = None
    if not args.no_trajectory_log:
        log_path = args.trajectory_log or default_trajectory_log_path(provider, model)

    with SimPolicyServer(runtime, args.port, log_path=log_path) as server:
        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, _handle_sigterm)
        effort_suffix = f", reasoning_effort={reasoning_effort}" if reasoning_effort else ""
        logger.info(
            "Serving NavAgent sim policy (%s, %s%s) at http://127.0.0.1:%d",
            provider,
            model,
            effort_suffix,
            server.server_port,
        )
        if server.log_path is not None:
            logger.info("Logging VLM queries to %s", server.log_path)
        if cache is not None:
            logger.info("Using local SHA-256 query cache at %s", cache.root)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
