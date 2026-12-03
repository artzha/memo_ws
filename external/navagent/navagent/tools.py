"""Request-local MCP tools for a single MEMO observation and predicted trajectory."""

from __future__ import annotations

import base64
from collections.abc import Sequence
import io
import json
from typing import Any

from mcp import types
from mcp.server import Server
import numpy as np
from PIL import Image


ACTION_HORIZON: int = 16
ACTION_DIM: int = 4
DT: float = 0.2
HEIGHT: int = 256
WIDTH: int = 416
MAX_VIEWS: int = 4
GOAL_POINTS: int = 5


def metric_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    """Validate and coerce ``value`` into a finite ``float64`` array of ``shape``."""
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite numeric array of shape {shape}")
    return array.astype(np.float64)


def _encode_view_png(view: Any) -> types.ImageContent:
    """Validate an RGB frame and encode it losslessly as base64 PNG."""
    image = np.asarray(view)
    if image.shape != (HEIGHT, WIDTH, 3) or image.dtype != np.uint8:
        raise ValueError(f"views must be {HEIGHT} x {WIDTH} uint8 RGB")
    encoded = io.BytesIO()
    Image.fromarray(image).save(encoded, format="PNG", compress_level=1)
    return types.ImageContent(
        type="image",
        mimeType="image/png",
        data=base64.b64encode(encoded.getvalue()).decode("ascii"),
    )


def format_route_task(task: str, goal_xy: np.ndarray) -> str:
    """Format task text with the local route window, matching ``memo_deployment.task_text.action_task_text``."""
    base, separator, preferences = task.partition("\nPreference:")
    if "follow the route through " not in base:
        points = ", ".join(f"({x:.1f}, {y:.1f})" for x, y in np.asarray(goal_xy, float).reshape(-1, 2))
        base += (
            f"\nfollow the route through {points}, in metres with x ahead and y to the left; "
            "you are at (0.0, 0.0)."
        )
    return base + (separator + preferences if separator else "")


def _build_observation_context(
    *,
    num_views: int,
    task: str,
    goal: np.ndarray,
    past: np.ndarray,
    frame_states: Any,
    include_frame_states: bool,
) -> dict[str, Any]:
    """Build the JSON-serializable numeric and language context for one snapshot."""
    context: dict[str, Any] = {
        "task": format_route_task(task, goal),
        "goal_xy_m": goal.tolist(),
        "past_poses_xyz_m_yaw_rad": past.tolist(),
        "past_pose_dt_s": DT,
        "view_order": "oldest to newest; the final view defines the coordinate frame",
    }
    if frame_states is not None:
        states = metric_array(frame_states, (num_views, 5), "frame_states")
        if np.any(np.diff(states[:, 0]) <= 0) or not np.allclose(states[-1], 0.0, atol=1e-5):
            raise ValueError("frame states must increase in time and end at the current zero pose")
        context["view_time_source"] = "measured"
        context["view_offsets_s"] = states[:, 0].tolist()
        if include_frame_states:
            context["frame_states_dt_s_xyz_m_yaw_rad"] = states.tolist()
    else:
        context["view_time_source"] = "nominal 1 s cadence; unavailable capture times may differ"
        context["view_offsets_s"] = list(range(1 - num_views, 1))
    return context


def observation_blocks(
    views: Sequence[Any],
    task: str,
    goal_xy: Any,
    past_poses: Any,
    frame_states: Any = None,
    *,
    include_frame_states: bool = False,
) -> list[types.TextContent | types.ImageContent]:
    """Serialize immutable image-time policy inputs into MCP content blocks."""
    if not 1 <= len(views) <= MAX_VIEWS:
        raise ValueError("expected one to four RGB views")
    if not isinstance(task, str):
        raise ValueError("task must be text")
    goal = metric_array(goal_xy, (GOAL_POINTS, 2), "goal")
    if not np.allclose(goal[2], 0.0):
        raise ValueError("the middle route point must be the footprint origin")
    past = metric_array(past_poses, (ACTION_HORIZON, ACTION_DIM), "past_poses")

    context = _build_observation_context(
        num_views=len(views),
        task=task,
        goal=goal,
        past=past,
        frame_states=frame_states,
        include_frame_states=include_frame_states,
    )
    blocks: list[types.TextContent | types.ImageContent] = [
        types.TextContent(type="text", text=json.dumps(context, allow_nan=False))
    ]
    blocks.extend(_encode_view_png(view) for view in views)
    return blocks


def _build_path_schema() -> dict[str, Any]:
    """JSON Schema for the ``step(actions)`` waypoint array."""
    return {
        "description": (
            f"Exactly {ACTION_HORIZON} future poses in time order, one every {DT} s. "
            f"The first is at +{DT} s and the last at +{ACTION_HORIZON * DT:g} s from the newest image. "
            "Express every pose in the same base_footprint frame fixed at that image."
        ),
        "type": "array",
        "minItems": ACTION_HORIZON,
        "maxItems": ACTION_HORIZON,
        "items": {
            "description": (
                "Four finite numbers [x, y, z, yaw]. Position is in metres from the robot's "
                "image-time origin, with x forward, y left and z up. Yaw is in radians "
                "from the image-time heading, positive counterclockwise."
            ),
            "type": "array",
            "minItems": ACTION_DIM,
            "maxItems": ACTION_DIM,
            "items": {"type": "number"},
        },
    }


def _build_tool_declarations() -> list[types.Tool]:
    """MCP declarations for ``observe`` and ``step``."""
    return [
        types.Tool(
            name="observe",
            description=(
                "Re-read the planning snapshot already in the initial input. Call with {} only "
                "when you need to inspect that evidence again. It returns the task and preferences, "
                "five local route or goal-hint points with the robot in the middle, 16 recent "
                "odometry poses, and up to four RGB views ordered oldest to newest. View offsets "
                "are in seconds relative to the newest image. Every call in this request returns "
                "the same snapshot. If you already have enough evidence, call step directly."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        ),
        types.Tool(
            name="step",
            description=(
                "Submit one short trajectory for the navigation controller. Call once when you "
                "have used the task, route or goal hint, and camera views to choose a traversable "
                "local path. Supply the robot pose you want at each future time in actions. "
                "For example, two poses with x = 0.1 then 0.2 place the second pose 0.2 m "
                "forward of the original robot position. If clearance is insufficient, submit "
                f"{ACTION_HORIZON} copies of [0, 0, 0, 0] to hold position. An accepted call "
                "ends this prediction and returns the trajectory to the controller."
            ),
            inputSchema={
                "type": "object",
                "properties": {"actions": _build_path_schema()},
                "required": ["actions"],
                "additionalProperties": False,
            },
        ),
    ]


class PlanTools:
    """Request-scoped in-memory MCP server exposing ``observe`` and ``step``."""

    def __init__(self, observation: list[types.TextContent | types.ImageContent]) -> None:
        self.waypoints: np.ndarray | None = None
        self.server = Server("navagent")
        declarations = _build_tool_declarations()

        @self.server.list_tools()
        async def list_tools() -> list[types.Tool]:
            return declarations

        @self.server.call_tool()
        async def call_tool(
            name: str,
            arguments: dict[str, Any],
        ) -> list[types.TextContent | types.ImageContent]:
            if name == "observe":
                return observation
            if name != "step":
                raise ValueError(f"unknown tool {name!r}")
            if self.waypoints is not None:
                raise ValueError("a path has already been returned for this request")
            self.waypoints = metric_array(
                arguments["actions"],
                (ACTION_HORIZON, ACTION_DIM),
                "waypoints",
            )
            return [types.TextContent(type="text", text="Path accepted for this observation.")]
