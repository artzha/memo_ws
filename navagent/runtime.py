"""Multimodal navigation policies implementing the public MEMO runtime interface."""

import asyncio
import math
import time

import httpx
from mcp.shared.memory import create_connected_server_and_client_session

from .credentials import read_api_key
from .providers import CONVERSATIONS
from .tools import ACTION_HORIZON, DT, HEIGHT, WIDTH, PlanTools, observation_blocks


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


def tool_content(result):
    if result.isError:
        raise ValueError("MCP rejected the navigation tool arguments")
    return result.content


class APIKeyUnavailable(RuntimeError):
    """The local configuration needs a key before submitting an observation."""


class NavAgentRuntime:
    """Synchronous PolicyRuntime.plan with a fresh local MCP session for every request."""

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

    def __init__(self, *, provider, model, api_key=None, timeout_s=5.0, max_turns=3,
                 include_frame_states=False, transport=None):
        self._explicit_key = api_key
        if provider not in CONVERSATIONS:
            raise ValueError("Choose the gemini, openai or anthropic provider")
        if not isinstance(model, str) or not model.strip() or model.strip() != model:
            raise ValueError("Supply the exact model identifier for the selected provider")
        if (not math.isfinite(timeout_s) or timeout_s <= 0 or type(max_turns) is not int
                or not 1 <= max_turns <= 8):
            raise ValueError("timeout_s must be positive and max_turns must be between 1 and 8")
        self.provider, self.model = provider, model
        self.timeout_s = timeout_s
        self.max_turns = max_turns
        self.include_frame_states = include_frame_states
        self.transport = transport

    def _current_key(self):
        try:
            return self._explicit_key or read_api_key(self.provider)
        except (OSError, ValueError):
            return None

    @property
    def key_configured(self):
        return bool(self._current_key())

    def plan(self, views, task, goal_xy, past_poses, noise=None, demo=None, frame_states=None):
        """Return (16 cumulative metric XYZYaw waypoints, timings in milliseconds)."""
        # The deployed no-memory policy ignores demo and optional per-image poses.
        # noise is an optional input to MEMO's local neural sampler.
        start = time.monotonic()
        # Pin the credential for this interaction. A dashboard replacement applies
        # to the next observation, including on an already-running policy server.
        api_key = self._current_key()
        if not api_key:
            raise APIKeyUnavailable(f"Configure the {self.provider} API key in the robot dashboard")
        if self.include_frame_states and frame_states is None:
            raise ValueError("frame_states are required for the configured policy")
        snapshot = observation_blocks(views, task, goal_xy, past_poses, frame_states,
                                      include_frame_states=self.include_frame_states)
        prepared = time.monotonic()
        tools = PlanTools(snapshot)
        remaining = self.timeout_s - (prepared - start)
        if remaining <= 0:
            raise TimeoutError("Planning deadline expired while preparing observations")
        model_timing = asyncio.run(asyncio.wait_for(self._run(tools, api_key), timeout=remaining))
        finished = time.monotonic()
        if finished - start > self.timeout_s:
            raise TimeoutError("Planning deadline expired")
        return tools.waypoints, {
            "preprocess_ms": (prepared - start) * 1000,
            "model_ms": (finished - prepared) * 1000,
            "total_ms": (finished - start) * 1000,
            "provider": self.provider,
            "model": self.model,
            **model_timing,
        }

    async def _run(self, tools, api_key):
        # Close the SDK's task group before raising an application error. In
        # particular, keep normal validation/HTTP exceptions out of its ExceptionGroup.
        error = None
        async with create_connected_server_and_client_session(tools.server) as session:
            try:
                declarations = (await session.list_tools()).tools
                observed = tool_content(await session.call_tool("observe", {}))
                conversation = CONVERSATIONS[self.provider](self.model, BRIEFING, declarations, observed)
                async with httpx.AsyncClient(transport=self.transport, timeout=self.timeout_s,
                                             headers=conversation.headers(api_key)) as client:
                    timing = await self._turns(client, session, conversation)
            except Exception as exc:
                error = exc
        if error is not None:
            raise error
        return timing

    async def _turns(self, client, session, conversation):
        turn_ms = []
        for turn in range(1, self.max_turns + 1):
            started = time.monotonic()
            response = await client.post(conversation.url, json=conversation.body)
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("Provider returned an invalid response")
            call = conversation.receive(body)
            content = tool_content(await session.call_tool(call.name, call.arguments))
            turn_ms.append((time.monotonic() - started) * 1000)
            if call.name == "step":
                timing = {"model_turns": turn, "turn_ms": turn_ms}
                # Providers can resolve an alias to a more specific deployment ID.
                if isinstance(body.get("model"), str):
                    timing["served_model"] = body["model"]
                return timing
            conversation.tool_result(call, content)
        raise ValueError("Navigation policy exhausted its tool-call budget without a path")
