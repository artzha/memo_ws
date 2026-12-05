"""Loopback HTTP policy server implementing MEMO's PolicyClient wire contract."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any

from memo_deployment.data_utils import model_info
from memo_deployment.edgellm_server import decode_request

from .runtime import APIKeyUnavailable, NavAgentRuntime
from .settings import DEFAULT_POLICY_TIMEOUT_S, POLICY_PORT, resolve_model, resolve_reasoning_effort
from .trajectories import QueryCache, TrajectoryLogger, default_trajectory_log_path


logger = logging.getLogger(__name__)

MAX_PLAN_REQUEST_BYTES: int = 2 * 1024 * 1024
MAX_KEY_REQUEST_BYTES: int = 4096


class BadRequestError(ValueError):
    """Raised when an incoming HTTP ``/plan`` wire payload is malformed."""


def _decode_plan_request(headers: Any, rfile: Any, policy: NavAgentRuntime) -> tuple[Any, ...]:
    """Read, validate, and decode a binary MEMO ``/plan`` request payload."""
    try:
        size = int(headers.get("Content-Length", "0"))
        # Four uncompressed 256x416 RGB frames occupy ~1.28 MB.
        if not 4 <= size <= MAX_PLAN_REQUEST_BYTES:
            raise BadRequestError("invalid MEMO policy request length")
        body = rfile.read(size)
        if len(body) != size:
            raise BadRequestError("truncated MEMO policy request")
        header_size = int.from_bytes(body[:4], byteorder="little")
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
        decoded = decode_request(body)
        if len(decoded) == 7:
            views, task, goal, past, demo, _route_uncertainty, states = decoded
            return views, task, goal, past, demo, states
        if len(decoded) == 6:
            return decoded
        raise BadRequestError("unexpected MEMO policy request arity")
    except BadRequestError:
        raise
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise BadRequestError("invalid MEMO policy request") from exc


class PolicyServer(ThreadingHTTPServer):
    """Loopback HTTP server bridging MEMO's ``PolicyClient`` to ``NavAgentRuntime``."""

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
        super().__init__(("127.0.0.1", port), PolicyHandler)


class PolicyHandler(BaseHTTPRequestHandler):
    """HTTP handler exposing ``GET /health`` and ``POST /plan``."""

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    server: PolicyServer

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
            **model_info(policy),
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
        }
        if policy.reasoning_effort is not None:
            payload["reasoning_effort"] = policy.reasoning_effort
        if self.server.log_path is not None:
            payload["trajectory_log"] = str(self.server.log_path)
        self.reply(200, payload)

    def _handle_set_api_key(self) -> None:
        """Accept an in-memory API key update over loopback (never written to disk)."""
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 2 <= size <= MAX_KEY_REQUEST_BYTES:
                raise ValueError("invalid key payload length")
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("truncated key payload")
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict) or payload.keys() != {"provider", "api_key"}:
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

    def do_POST(self) -> None:
        if self.path == "/api-key":
            self._handle_set_api_key()
            return
        if self.path != "/plan":
            self.close_connection = True
            self.reply(404, {"error": "unknown endpoint"})
            return

        started = time.perf_counter()
        policy = self.server.runtime
        try:
            views, task, goal, past, demo, states = _decode_plan_request(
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
                {"error": f"Configure the {policy.provider} API key in the robot dashboard"},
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
            # Provider exceptions carry HTTP status codes only, never credentials.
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
            self.log_error("policy request failed (%s)", type(exc).__name__)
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
        # Return only waypoints and lightweight timing (never raw base64 traces).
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
            parser.error("Start the native MEMO checkpoint with external/navagent/scripts/run.sh policy")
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

    with PolicyServer(runtime, args.port, log_path=log_path) as server:
        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, _handle_sigterm)
        effort_suffix = f", reasoning_effort={reasoning_effort}" if reasoning_effort else ""
        logger.info("Serving NavAgent (%s, %s%s) at http://127.0.0.1:%d", provider, model, effort_suffix, server.server_port)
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
