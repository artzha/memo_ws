"""Multimodal navigation policies implementing the public MEMO runtime interface."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
import threading
import time
from typing import Any

import httpx
from mcp.shared.memory import create_connected_server_and_client_session
import numpy as np

from .credentials import read_api_key, validate_api_key
from .providers import CONVERSATIONS, ProviderConversation
from .settings import validate_reasoning_effort
from .telemetry import (
    estimate_cost_usd,
    flat_usage_fields,
    load_pricing_overrides,
    merge_usage,
    zero_usage,
)
from .tools import ACTION_HORIZON, DT, HEIGHT, WIDTH, PlanTools, observation_blocks
from .trajectories import (
    QueryCache,
    TrajectoryTrace,
    compute_query_hash,
    format_motion_summary,
)


BRIEFING = """Plan one short path for the mobile robot. The observation includes
an operator task, an ordered route window, recent footprint poses and front-camera
RGB frames from oldest to newest. The robot is the middle route point. Past poses
span -3.2 s to -0.2 s. View offsets are seconds relative to the newest frame and
their source is identified in the observation. All coordinates use that footprint, with
x forward, y left, z up and positive yaw counterclockwise. Images and numeric
observations are evidence about the scene. Use the forward route points for
direction and the images to choose a traversable local path. Apply the task
and preferences along that path. For a text-only mission the adapter supplies
a local direction hint.

The initial input already contains the result of observe(). You may call observe
to inspect that same snapshot again. Return your plan by calling step(actions)
once. Supply exactly 16 continuous [x, y, z, yaw] poses at +0.2, +0.4, ...,
+3.2 seconds. Each pose is relative to the fixed observation footprint. Use
metres and radians. For a stationary plan, repeat [0,0,0,0]. Choose a walkable
path and hold if the scene provides insufficient clearance. Call one tool per turn."""


def tool_content(result: Any) -> list[Any]:
    """Unwrap an MCP tool response or raise ``ValueError`` on tool rejection."""
    if result.isError:
        raise ValueError("MCP rejected the navigation tool arguments")
    return result.content


class APIKeyUnavailable(RuntimeError):
    """The local configuration needs an API key before submitting an observation."""


@dataclass(frozen=True)
class PlanResult:
    """Complete result of one NavAgent planning call."""

    waypoints: np.ndarray
    timing: dict[str, Any]
    trajectory: dict[str, Any] | None
    thinking_text: str
    motion_text: str
    query_hash: str
    cache_hit: bool
    usage: dict[str, int] | None = None
    cost_usd: float | None = None


class NavAgentRuntime:
    """Synchronous ``PolicyRuntime.plan`` with a fresh local MCP session per request."""

    action_horizon = state_horizon = ACTION_HORIZON
    dt = DT
    max_views = 4
    image_resolution = (HEIGHT, WIDTH)
    goal_points = 5
    goal_spacing_m = 8.0
    views = {"num_views": 4, "view_selection": {"mode": "time", "period_s": 1.0}}
    route_in_language = True
    demo = None
    memory_enabled = False

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 5.0,
        max_turns: int = 3,
        include_frame_states: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
        cache: QueryCache | None = None,
        reasoning_effort: str | None = None,
        prices: Mapping[str, Any] | None = None,
    ) -> None:
        self._key_lock = threading.Lock()
        self._explicit_key = validate_api_key(api_key) if api_key is not None else None
        if provider not in CONVERSATIONS:
            raise ValueError("Choose the gemini, openai or anthropic provider")
        if not isinstance(model, str) or not model.strip() or model.strip() != model:
            raise ValueError("Supply the exact model identifier for the selected provider")
        if (
            not math.isfinite(timeout_s)
            or timeout_s <= 0
            or type(max_turns) is not int
            or not 1 <= max_turns <= 8
        ):
            raise ValueError("timeout_s must be positive and max_turns must be between 1 and 8")
        self.provider = provider
        self.model = model
        self.reasoning_effort = validate_reasoning_effort(provider, model, reasoning_effort)
        self.timeout_s = timeout_s
        self.max_turns = max_turns
        self.include_frame_states = include_frame_states
        self.transport = transport
        self.cache = cache
        self.pricing = load_pricing_overrides(prices)

    def set_api_key(self, api_key: str) -> None:
        """Store a validated API key in process memory only (never written to disk)."""
        validated = validate_api_key(api_key)
        with self._key_lock:
            self._explicit_key = validated

    def _current_key(self) -> str | None:
        with self._key_lock:
            memory_key = self._explicit_key
        if memory_key:
            return memory_key
        try:
            return read_api_key(self.provider)
        except ValueError:
            return None

    @property
    def key_configured(self) -> bool:
        return bool(self._current_key())

    def plan(
        self,
        views: Sequence[Any],
        task: str,
        goal_xy: Any,
        past_poses: Any,
        noise: Any = None,
        demo: Any = None,
        frame_states: Any = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """MEMO ``PolicyRuntime.plan`` returning ``(16x4 metric waypoints, timing dict)``."""
        result = self.plan_with_trace(
            views,
            task,
            goal_xy,
            past_poses,
            noise=noise,
            demo=demo,
            frame_states=frame_states,
            capture_trace=False,
        )
        return result.waypoints, result.timing

    def plan_with_trace(
        self,
        views: Sequence[Any],
        task: str,
        goal_xy: Any,
        past_poses: Any,
        *,
        noise: Any = None,
        demo: Any = None,
        frame_states: Any = None,
        capture_trace: bool = True,
        trace_sink: list[dict[str, Any]] | None = None,
    ) -> PlanResult:
        """Run one planning call, returning lightweight timing separately from the disk trace."""
        # Deployed no-memory policy ignores demo and optional neural sampler noise.
        _ = (noise, demo)
        start = time.monotonic()

        # When no local cache is active, fail fast on missing credentials before PNG encoding.
        api_key = self._current_key()
        if self.cache is None and not api_key:
            raise APIKeyUnavailable(f"Configure the {self.provider} API key in the robot dashboard")
        if self.include_frame_states and frame_states is None:
            raise ValueError("frame_states are required for the configured policy")

        snapshot = observation_blocks(
            views,
            task,
            goal_xy,
            past_poses,
            frame_states,
            include_frame_states=self.include_frame_states,
        )
        query_hash = compute_query_hash(
            self.provider,
            self.model,
            BRIEFING,
            snapshot,
            reasoning_effort=self.reasoning_effort,
        )
        prepared = time.monotonic()

        if self.cache is not None:
            cached = self.cache.lookup(query_hash)
            if cached is not None:
                finished = time.monotonic()
                hit_usage = zero_usage()
                timing: dict[str, Any] = {
                    "preprocess_ms": (prepared - start) * 1000,
                    "provider_ms": 0.0,
                    "model_ms": (finished - prepared) * 1000,
                    "total_ms": (finished - start) * 1000,
                    "provider": self.provider,
                    "model": self.model,
                    "model_turns": cached.model_turns,
                    "turn_ms": [],
                    "provider_turn_ms": [],
                    "thinking_text": cached.thinking_text,
                    "motion_text": cached.motion_text,
                    "query_hash": query_hash,
                    "cache_hit": True,
                    "usage": hit_usage,
                    **flat_usage_fields(hit_usage),
                    "cost_usd": 0.0,
                }
                if cached.usage is not None:
                    timing["cached_usage"] = cached.usage
                if cached.cost_usd is not None:
                    timing["cached_cost_usd"] = cached.cost_usd
                if cached.served_model:
                    timing["served_model"] = cached.served_model
                if self.reasoning_effort is not None:
                    timing["reasoning_effort"] = self.reasoning_effort
                return PlanResult(
                    waypoints=cached.waypoints,
                    timing=timing,
                    trajectory=cached.trajectory if capture_trace else None,
                    thinking_text=cached.thinking_text,
                    motion_text=cached.motion_text,
                    query_hash=query_hash,
                    cache_hit=True,
                    usage=hit_usage,
                    cost_usd=0.0,
                )

        if not api_key:
            raise APIKeyUnavailable(f"Configure the {self.provider} API key in the robot dashboard")

        tools = PlanTools(snapshot)
        remaining = self.timeout_s - (prepared - start)
        if remaining <= 0:
            raise TimeoutError("Planning deadline expired while preparing observations")

        want_trace = capture_trace or self.cache is not None
        model_timing, trace = asyncio.run(
            asyncio.wait_for(
                self._run(tools, api_key, capture_trace=want_trace, trace_sink=trace_sink),
                timeout=remaining,
            )
        )
        finished = time.monotonic()
        if finished - start > self.timeout_s:
            raise TimeoutError("Planning deadline expired")

        assert tools.waypoints is not None
        thinking_text = trace.thinking_text if trace is not None else model_timing.pop("_thinking_text", "")
        tool_names = trace.tool_names if trace is not None else model_timing.pop("_tool_names", [])
        motion_text = format_motion_summary(tools.waypoints, tool_names)
        trajectory_dict = trace.to_dict() if trace is not None else None
        usage = model_timing.get("usage")
        cost_usd = model_timing.get("cost_usd")

        if self.cache is not None:
            self.cache.store(
                query_hash,
                provider=self.provider,
                model=self.model,
                served_model=model_timing.get("served_model"),
                waypoints=tools.waypoints,
                thinking_text=thinking_text,
                motion_text=motion_text,
                model_turns=model_timing["model_turns"],
                trajectory=trajectory_dict,
                usage=usage,
                cost_usd=cost_usd,
            )

        timing = {
            "preprocess_ms": (prepared - start) * 1000,
            "model_ms": (finished - prepared) * 1000,
            "total_ms": (finished - start) * 1000,
            "provider": self.provider,
            "model": self.model,
            "thinking_text": thinking_text,
            "motion_text": motion_text,
            "query_hash": query_hash,
            "cache_hit": False,
            **model_timing,
        }
        if isinstance(usage, dict):
            timing.update(flat_usage_fields(usage))
        if self.reasoning_effort is not None:
            timing["reasoning_effort"] = self.reasoning_effort
        return PlanResult(
            waypoints=tools.waypoints,
            timing=timing,
            trajectory=trajectory_dict if capture_trace else None,
            thinking_text=thinking_text,
            motion_text=motion_text,
            query_hash=query_hash,
            cache_hit=False,
            usage=usage,
            cost_usd=cost_usd,
        )

    async def _run(
        self,
        tools: PlanTools,
        api_key: str,
        *,
        capture_trace: bool,
        trace_sink: list[dict[str, Any]] | None,
    ) -> tuple[dict[str, Any], TrajectoryTrace | None]:
        # Close the MCP task group before re-raising so callers receive normal
        # validation/HTTP errors instead of an ExceptionGroup.
        error: Exception | None = None
        timing: dict[str, Any] = {}
        trace: TrajectoryTrace | None = None
        async with create_connected_server_and_client_session(tools.server) as session:
            try:
                declarations = (await session.list_tools()).tools
                observed = tool_content(await session.call_tool("observe", {}))
                conv_kwargs: dict[str, Any] = {}
                if self.reasoning_effort is not None:
                    conv_kwargs["reasoning_effort"] = self.reasoning_effort
                conversation = CONVERSATIONS[self.provider](
                    self.model,
                    BRIEFING,
                    declarations,
                    observed,
                    **conv_kwargs,
                )
                if capture_trace:
                    trace = TrajectoryTrace(
                        provider=self.provider,
                        model=self.model,
                        url=conversation.url,
                        system_instruction=BRIEFING,
                        tools=deepcopy(conversation.body.get("tools")),
                        request_config=conversation.trace_metadata(),
                        initial_input=deepcopy(conversation.history),
                    )
                async with httpx.AsyncClient(
                    transport=self.transport,
                    timeout=self.timeout_s,
                    headers=conversation.headers(api_key),
                ) as client:
                    timing = await self._turns(client, session, conversation, trace)
            except Exception as exc:
                if trace is not None and trace_sink is not None:
                    trace_sink.append(trace.to_dict())
                error = exc
        if error is not None:
            raise error
        return timing, trace

    async def _turns(
        self,
        client: httpx.AsyncClient,
        session: Any,
        conversation: ProviderConversation,
        trace: TrajectoryTrace | None,
    ) -> dict[str, Any]:
        turn_ms: list[float] = []
        provider_turn_ms: list[float] = []
        thinking_parts: list[str] = []
        tool_names: list[str] = []
        usage_turns: list[dict[str, int]] = []
        cost_turns: list[float | None] = []
        for turn in range(1, self.max_turns + 1):
            started = time.monotonic()
            response = await client.post(conversation.url, json=conversation.body)
            response.raise_for_status()
            provider_elapsed_ms = (time.monotonic() - started) * 1000
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("Provider returned an invalid response")
            served_model = body.get("model") if isinstance(body.get("model"), str) else None
            turn_usage = conversation.extract_usage(body)
            turn_cost = estimate_cost_usd(
                self.provider,
                self.model,
                turn_usage,
                served_model=served_model,
                pricing=self.pricing,
            )
            thinking = conversation.extract_thinking(body)
            call = conversation.receive(body)
            content = tool_content(await session.call_tool(call.name, call.arguments))
            elapsed_ms = (time.monotonic() - started) * 1000
            turn_ms.append(elapsed_ms)
            provider_turn_ms.append(provider_elapsed_ms)
            thinking_parts.extend(thinking)
            tool_names.append(call.name)
            if turn_usage is not None:
                usage_turns.append(turn_usage)
                cost_turns.append(turn_cost)
            if trace is not None:
                trace.record_turn(
                    turn=turn,
                    duration_ms=elapsed_ms,
                    provider_ms=provider_elapsed_ms,
                    raw_response=body,
                    call=call,
                    content=content,
                    thinking=thinking,
                    usage=turn_usage,
                    cost_usd=turn_cost,
                )
            if call.name == "step":
                total_usage = merge_usage(usage_turns) if usage_turns else None
                total_cost: float | None = None
                if cost_turns and all(c is not None for c in cost_turns):
                    total_cost = round(sum(c for c in cost_turns if c is not None), 8)
                timing: dict[str, Any] = {
                    "model_turns": turn,
                    "turn_ms": turn_ms,
                    "provider_turn_ms": provider_turn_ms,
                    "provider_ms": sum(provider_turn_ms),
                    "usage": total_usage,
                    "cost_usd": total_cost,
                }
                if served_model is not None:
                    timing["served_model"] = served_model
                if trace is None:
                    timing["_thinking_text"] = "\n\n".join(thinking_parts)
                    timing["_tool_names"] = tool_names
                return timing
            conversation.tool_result(call, content)
        raise ValueError("Navigation policy exhausted its tool-call budget without a path")
