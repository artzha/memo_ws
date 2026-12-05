"""Local JSONL trajectory logging and content-addressed VLM query caching."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any

import numpy as np

from .providers import ToolCall
from .settings import workspace_root
from .telemetry import merge_usage, normalize_usage
from .tools import ACTION_DIM, ACTION_HORIZON, metric_array


logger = logging.getLogger(__name__)


def serialize_mcp_parts(parts: Sequence[Any]) -> list[dict[str, Any]]:
    """Serialize MCP content blocks into JSON-safe dictionaries."""
    serialized: list[dict[str, Any]] = []
    for part in parts:
        if part.type == "text":
            serialized.append({"type": part.type, "text": part.text})
        else:
            serialized.append(
                {
                    "type": part.type,
                    "mime_type": part.mimeType,
                    "data": part.data,
                }
            )
    return serialized


def compute_query_hash(
    provider: str,
    model: str,
    system_instruction: str,
    observation_blocks: Sequence[Any],
    *,
    reasoning_effort: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 cache key for one VLM planning query."""
    payload: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "system_instruction": system_instruction,
        "observation": serialize_mcp_parts(observation_blocks),
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def format_motion_summary(waypoints: np.ndarray, tool_names: Sequence[str] = ()) -> str:
    """Format a compact human-readable description of a predicted trajectory."""
    calls = " -> ".join(tool_names) if tool_names else "step"
    if not np.any(np.abs(waypoints) > 1e-6):
        return f"{calls}: hold position ({len(waypoints)}x [0, 0, 0, 0])"
    end_x, end_y, end_z, end_yaw = waypoints[-1]
    return (
        f"{calls}: {len(waypoints)} poses "
        f"(final x={end_x:.2f}m, y={end_y:.2f}m, z={end_z:.2f}m, yaw={end_yaw:.2f}rad)"
    )


def default_trajectory_log_path(provider: str, model: str) -> Path:
    """Return a timestamped JSONL path under ``data/navagent/trajectories/``."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
    return workspace_root() / "data" / "navagent" / "trajectories" / f"{stamp}_{provider}_{safe_model}.jsonl"


def _to_json_array(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else value


@dataclass
class TrajectoryTrace:
    """Structured multi-turn trace captured during a single planning request."""

    provider: str
    model: str
    url: str
    system_instruction: str
    tools: Any
    request_config: dict[str, Any]
    initial_input: list[dict[str, Any]]
    served_model: str | None = None
    turns: list[dict[str, Any]] = field(default_factory=list)
    thinking_parts: list[str] = field(default_factory=list)

    def record_turn(
        self,
        *,
        turn: int,
        duration_ms: float,
        raw_response: dict[str, Any],
        call: ToolCall,
        content: Sequence[Any],
        thinking: Sequence[str] = (),
        provider_ms: float | None = None,
        usage: dict[str, int] | None = None,
        cost_usd: float | None = None,
    ) -> None:
        """Append one completed tool turn to the trace."""
        if isinstance(raw_response.get("model"), str):
            self.served_model = raw_response["model"]
        cleaned_thinking = [text for text in thinking if text]
        self.thinking_parts.extend(cleaned_thinking)
        entry: dict[str, Any] = {
            "turn": turn,
            "duration_ms": duration_ms,
            "raw_response": deepcopy(raw_response),
            "thinking": cleaned_thinking,
            "tool_call": {
                "id": call.id,
                "name": call.name,
                "arguments": deepcopy(call.arguments),
            },
            "tool_result": serialize_mcp_parts(content),
        }
        if provider_ms is not None:
            entry["provider_ms"] = provider_ms
        if usage is not None:
            entry["usage"] = normalize_usage(usage)
        if cost_usd is not None:
            entry["cost_usd"] = cost_usd
        self.turns.append(entry)

    @property
    def thinking_text(self) -> str:
        return "\n\n".join(self.thinking_parts)

    @property
    def tool_names(self) -> list[str]:
        return [entry["tool_call"]["name"] for entry in self.turns]

    @property
    def total_usage(self) -> dict[str, int] | None:
        turn_usages = [entry["usage"] for entry in self.turns if isinstance(entry.get("usage"), dict)]
        return merge_usage(turn_usages) if turn_usages else None

    @property
    def total_cost_usd(self) -> float | None:
        costs = [entry["cost_usd"] for entry in self.turns if isinstance(entry.get("cost_usd"), (int, float))]
        if not costs:
            return None
        # Only report a summed cost when every turn with usage was priced.
        turns_with_usage = sum(1 for entry in self.turns if isinstance(entry.get("usage"), dict))
        if turns_with_usage and len(costs) < turns_with_usage:
            return None
        return round(float(sum(costs)), 8)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "served_model": self.served_model,
            "url": self.url,
            "system_instruction": self.system_instruction,
            "tools": deepcopy(self.tools),
            "request_config": deepcopy(self.request_config),
            "initial_input": self.initial_input,
            "turns": self.turns,
        }
        usage = self.total_usage
        if usage is not None:
            payload["usage"] = usage
        cost_usd = self.total_cost_usd
        if cost_usd is not None:
            payload["cost_usd"] = cost_usd
        return payload


@dataclass(frozen=True)
class CachedPlan:
    """Validated VLM plan loaded from the local SHA-256 query cache."""

    waypoints: np.ndarray
    thinking_text: str
    motion_text: str
    served_model: str | None
    model_turns: int
    trajectory: dict[str, Any] | None
    usage: dict[str, int] | None = None
    cost_usd: float | None = None


class QueryCache:
    """Content-addressed local JSON cache for deterministic VLM replay."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def entry_path(self, query_hash: str) -> Path:
        return self.root / query_hash[:2] / f"{query_hash}.json"

    def lookup(self, query_hash: str) -> CachedPlan | None:
        """Load and validate a cached VLM plan, returning ``None`` on miss or corruption."""
        path = self.entry_path(query_hash)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable cache entry %s: %s", path, exc)
            return None

        if not isinstance(raw, dict):
            return None
        try:
            waypoints = metric_array(raw["waypoints"], (ACTION_HORIZON, ACTION_DIM), "cached waypoints")
        except (KeyError, ValueError) as exc:
            logger.warning("Ignoring invalid cached waypoints in %s: %s", path, exc)
            return None

        thinking_text = raw.get("thinking_text") if isinstance(raw.get("thinking_text"), str) else ""
        motion_text = (
            raw.get("motion_text")
            if isinstance(raw.get("motion_text"), str)
            else format_motion_summary(waypoints)
        )
        served_model = raw.get("served_model") if isinstance(raw.get("served_model"), str) else None
        model_turns = raw.get("model_turns") if isinstance(raw.get("model_turns"), int) else 1
        trajectory = raw.get("agent_trajectory") if isinstance(raw.get("agent_trajectory"), dict) else None
        raw_usage = raw.get("usage")
        usage = normalize_usage(raw_usage) if isinstance(raw_usage, dict) else None
        raw_cost = raw.get("cost_usd")
        cost_usd = float(raw_cost) if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) else None
        return CachedPlan(
            waypoints=waypoints,
            thinking_text=thinking_text,
            motion_text=motion_text,
            served_model=served_model,
            model_turns=model_turns,
            trajectory=trajectory,
            usage=usage,
            cost_usd=cost_usd,
        )

    def store(
        self,
        query_hash: str,
        *,
        provider: str,
        model: str,
        served_model: str | None,
        waypoints: np.ndarray,
        thinking_text: str,
        motion_text: str,
        model_turns: int,
        trajectory: dict[str, Any] | None,
        usage: dict[str, int] | None = None,
        cost_usd: float | None = None,
    ) -> None:
        """Atomically persist one validated VLM response into the local cache."""
        target = self.entry_path(query_hash)
        payload = {
            "query_hash": query_hash,
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "provider": provider,
            "model": model,
            "served_model": served_model,
            "model_turns": model_turns,
            "thinking_text": thinking_text,
            "motion_text": motion_text,
            "waypoints": waypoints.tolist(),
            "agent_trajectory": trajectory,
        }
        if usage is not None:
            payload["usage"] = normalize_usage(usage)
        if cost_usd is not None:
            payload["cost_usd"] = cost_usd
        encoded = (json.dumps(payload, allow_nan=False) + "\n").encode("utf-8")
        with self._lock:
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".cache.")
                try:
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(encoded)
                        handle.flush()
                    os.replace(tmp_name, target)
                finally:
                    Path(tmp_name).unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Could not write VLM cache entry %s: %s", target, exc)


class TrajectoryLogger:
    """Thread-safe append-only JSONL logger for VLM planning queries and traces."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path: Path | None = Path(log_path) if log_path else None
        self._lock = threading.Lock()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self.log_path is not None

    def _write(self, record: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        line = json.dumps(record, allow_nan=False) + "\n"
        with self._lock:
            try:
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
            except OSError as exc:
                logger.warning("Failed to append trajectory log %s: %s", self.log_path, exc)

    def _base_record(
        self,
        *,
        status: str,
        provider: str,
        model: str,
        task: str,
        goal_xy: Any,
        past_poses: Any,
        frame_states: Any = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "unix_time": time.time(),
            "status": status,
            "provider": provider,
            "model": model,
            "task": task,
            "goal_xy": _to_json_array(goal_xy),
            "past_poses": _to_json_array(past_poses),
        }
        if frame_states is not None:
            record["frame_states"] = _to_json_array(frame_states)
        return record

    def log_success(
        self,
        *,
        provider: str,
        model: str,
        task: str,
        goal_xy: Any,
        past_poses: Any,
        frame_states: Any,
        waypoints: np.ndarray,
        timing: dict[str, Any],
        thinking_text: str,
        motion_text: str,
        query_hash: str,
        cache_hit: bool,
        trajectory: dict[str, Any] | None,
        usage: dict[str, int] | None = None,
        cost_usd: float | None = None,
    ) -> None:
        """Append a completed planning query record to JSONL."""
        record = self._base_record(
            status="ok",
            provider=provider,
            model=model,
            task=task,
            goal_xy=goal_xy,
            past_poses=past_poses,
            frame_states=frame_states,
        )
        resolved_usage = usage if usage is not None else (
            timing.get("usage") if isinstance(timing.get("usage"), dict) else None
        )
        resolved_cost = cost_usd if cost_usd is not None else timing.get("cost_usd")
        latency_ms = {
            key: timing[key]
            for key in ("preprocess_ms", "provider_ms", "model_ms", "server_ms", "total_ms", "turn_ms")
            if key in timing and timing[key] is not None
        }
        record.update(
            {
                "query_hash": query_hash,
                "cache_hit": cache_hit,
                "served_model": timing.get("served_model"),
                "thinking_text": thinking_text,
                "motion_text": motion_text,
                "waypoints": waypoints.tolist(),
                "timing": timing,
                "latency_ms": latency_ms,
                "usage": normalize_usage(resolved_usage) if resolved_usage is not None else None,
                "cost_usd": resolved_cost,
            }
        )
        if trajectory is not None:
            record["agent_trajectory"] = trajectory
        self._write(record)

    def log_failure(
        self,
        *,
        status: str,
        error_type: str,
        provider: str,
        model: str,
        task: str,
        goal_xy: Any,
        past_poses: Any,
        frame_states: Any = None,
        partial_trajectory: dict[str, Any] | None = None,
        elapsed_ms: float | None = None,
        usage: dict[str, int] | None = None,
        cost_usd: float | None = None,
    ) -> None:
        """Append a failed or validation-rejected query record (with any partial turns)."""
        record = self._base_record(
            status=status,
            provider=provider,
            model=model,
            task=task,
            goal_xy=goal_xy,
            past_poses=past_poses,
            frame_states=frame_states,
        )
        record["error_type"] = error_type
        if elapsed_ms is not None:
            record["elapsed_ms"] = elapsed_ms
        resolved_usage = usage
        if resolved_usage is None and isinstance(partial_trajectory, dict):
            raw_usage = partial_trajectory.get("usage")
            if isinstance(raw_usage, dict):
                resolved_usage = raw_usage
        if resolved_usage is not None:
            record["usage"] = normalize_usage(resolved_usage)
        resolved_cost = cost_usd
        if resolved_cost is None and isinstance(partial_trajectory, dict):
            raw_cost = partial_trajectory.get("cost_usd")
            if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
                resolved_cost = float(raw_cost)
        if resolved_cost is not None:
            record["cost_usd"] = resolved_cost
        if partial_trajectory is not None:
            record["agent_trajectory"] = partial_trajectory
        self._write(record)

    def log_reset(
        self,
        *,
        provider: str,
        model: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Append a mission-reset boundary marker to the JSONL trajectory log."""
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "unix_time": time.time(),
            "status": "reset",
            "event": "mission_reset",
            "provider": provider,
            "model": model,
        }
        if metadata:
            record["metadata"] = metadata
        self._write(record)
