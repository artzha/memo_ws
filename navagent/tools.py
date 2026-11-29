"""Request-local MCP tools for a single MEMO observation and its predicted path."""

import base64
import io
import json

import numpy as np
from mcp import types
from mcp.server import Server
from PIL import Image


ACTION_HORIZON = 16
DT = 0.2
HEIGHT, WIDTH = 256, 416


def metric_array(value, shape, name):
    """Keep actual real numbers; strings and non-finite values are invalid."""
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite numeric array of shape {shape}")
    return array.astype(np.float64)


def observation_blocks(views, task, goal_xy, past_poses, frame_states=None, *, include_frame_states=False):
    """Serialize the immutable, image-time policy inputs for every provider."""
    from memo_deployment.task_text import action_task_text

    if not 1 <= len(views) <= 4:
        raise ValueError("expected one to four RGB views")
    if not isinstance(task, str):
        raise ValueError("task must be text")
    goal = metric_array(goal_xy, (5, 2), "goal")
    if not np.allclose(goal[2], 0.0):
        raise ValueError("the middle route point must be the footprint origin")
    past = metric_array(past_poses, (16, 4), "past_poses")
    context = {
        "task": action_task_text(task, goal, route_in_language=True),
        "goal_xy_m": goal.tolist(),
        "past_poses_xyz_m_yaw_rad": past.tolist(),
        "past_pose_dt_s": DT,
        "view_order": "oldest to newest; the final view defines the coordinate frame",
    }
    if frame_states is not None:
        states = metric_array(frame_states, (len(views), 5), "frame_states")
        if np.any(np.diff(states[:, 0]) <= 0) or not np.allclose(states[-1], 0.0, atol=1e-5):
            raise ValueError("frame states must increase in time and end at the current zero pose")
        context["view_time_source"] = "measured"
        context["view_offsets_s"] = states[:, 0].tolist()
        if include_frame_states:
            context["frame_states_dt_s_xyz_m_yaw_rad"] = states.tolist()
    else:
        context["view_time_source"] = "nominal 1 s cadence; unavailable capture times may differ"
        context["view_offsets_s"] = list(range(1 - len(views), 1))
    blocks = [types.TextContent(type="text", text=json.dumps(context, allow_nan=False))]
    for view in views:
        image = np.asarray(view)
        if image.shape != (HEIGHT, WIDTH, 3) or image.dtype != np.uint8:
            raise ValueError(f"views must be {HEIGHT} x {WIDTH} uint8 RGB")
        # Use PNG to preserve the exact RGB pixels while transmitting native image parts.
        encoded = io.BytesIO()
        Image.fromarray(image).save(encoded, format="PNG", compress_level=1)
        blocks.append(types.ImageContent(type="image", mimeType="image/png",
                                         data=base64.b64encode(encoded.getvalue()).decode("ascii")))
    return blocks


class PlanTools:
    """One server per plan. step records a prediction for the existing ROS controller."""

    def __init__(self, observation):
        self.waypoints = None
        self.server = Server("navagent")
        path_schema = {
            "description": (
                f"Exactly {ACTION_HORIZON} future poses in time order, one every {DT} s. "
                f"The first is at +{DT} s and the last at +{ACTION_HORIZON * DT:g} s from the newest image. "
                "Express every pose in the same base_footprint frame fixed at that image."
            ),
            "type": "array", "minItems": ACTION_HORIZON, "maxItems": ACTION_HORIZON,
            "items": {
                "description": (
                    "Four finite numbers [x, y, z, yaw]. Position is in metres from the robot's "
                    "image-time origin, with x forward, y left and z up. Yaw is in radians "
                    "from the image-time heading, positive counterclockwise."
                ),
                "type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number"},
            },
        }
        declarations = [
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
                inputSchema={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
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
                inputSchema={"type": "object", "properties": {"actions": path_schema},
                             "required": ["actions"], "additionalProperties": False},
            ),
        ]

        @self.server.list_tools()
        async def list_tools():
            return declarations

        @self.server.call_tool()
        async def call_tool(name, arguments):
            if name == "observe":
                return observation
            if name != "step":
                raise ValueError(f"unknown tool {name!r}")
            if self.waypoints is not None:
                raise ValueError("a path has already been returned for this request")
            self.waypoints = metric_array(arguments["actions"], (ACTION_HORIZON, 4), "waypoints")
            return [types.TextContent(type="text", text="Path accepted for this observation.")]
