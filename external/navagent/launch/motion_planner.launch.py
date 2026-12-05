"""Launch memo_deployment's motion_planner adapter, optional replan gate, and VLM replay publisher."""

from __future__ import annotations

import os
from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _build_actions(context):
    namespace = LaunchConfiguration("namespace").perform(context).rstrip("/") or "/memo"
    backend_port = int(LaunchConfiguration("backend_port").perform(context))
    backend_timeout_s = float(LaunchConfiguration("backend_timeout_s").perform(context))
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() in ("true", "1", "yes")
    enable_vlm_plan_pub = (
        LaunchConfiguration("enable_vlm_plan_pub").perform(context).lower() in ("true", "1", "yes")
    )
    enable_replan_gate = (
        LaunchConfiguration("enable_replan_gate").perform(context).lower() in ("true", "1", "yes")
    )
    replan_dist_m = LaunchConfiguration("replan_dist_m").perform(context)
    max_plan_age_s = LaunchConfiguration("max_plan_age_s").perform(context)

    config_dir = Path(get_package_share_directory("memo_deployment")) / "config"
    node_name = "memo_motion_planner" if namespace == "/memo" else f"{namespace.lstrip('/')}_motion_planner"
    public_action = f"{namespace}/motion_plan"
    planner_action = f"{namespace}/motion_plan_backend" if enable_replan_gate else public_action
    topics = {
        "action_name": planner_action,
        "plan_topic": f"{namespace}/plan",
        "plan_image_topic": f"{namespace}/plan_image/compressed",
        "status_topic": f"{namespace}/status",
        "ui_frame_topic": f"{namespace}/ui_frame",
        "preferences_topic": f"{namespace}/preferences",
        "preferences_state_topic": f"{namespace}/preferences_state",
    }

    actions = [
        Node(
            package="memo_deployment",
            executable="motion_planner",
            name=node_name,
            output="screen",
            parameters=[
                str(config_dir / "motion_planner.yaml"),
                str(config_dir / "route_window.yaml"),
                {
                    **topics,
                    "backend.type": "http",
                    "backend.host": "127.0.0.1",
                    "backend.port": backend_port,
                    "backend.timeout_s": backend_timeout_s,
                    "use_sim_time": use_sim_time,
                },
            ],
        )
    ]

    navagent_root = Path(__file__).resolve().parents[1]
    workspace = Path(os.environ.get("ROS_WORKSPACE") or navagent_root.parents[1])
    venv_python = workspace / "build" / "navagent" / "venv" / "bin" / "python"
    python_exe = str(venv_python) if venv_python.is_file() else sys.executable
    env = dict(os.environ)
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{navagent_root}:{existing_py}" if existing_py else str(navagent_root)

    if enable_replan_gate:
        actions.append(
            ExecuteProcess(
                cmd=[
                    python_exe,
                    "-m",
                    "navagent.replan_gate",
                    "--action",
                    public_action,
                    "--backend-action",
                    planner_action,
                    "--replan-dist",
                    replan_dist_m,
                    "--max-plan-age",
                    max_plan_age_s,
                ],
                output="screen",
                additional_env=env,
            )
        )

    if enable_vlm_plan_pub:
        actions.append(
            ExecuteProcess(
                cmd=[
                    python_exe,
                    "-m",
                    "navagent.vlm_plan_node",
                    "bridge",
                    "--namespace",
                    namespace,
                    "--output-topic",
                    f"{namespace}/vlm_plan",
                ],
                output="screen",
                additional_env=env,
            )
        )
    return actions


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument("namespace", default_value="/memo"),
            DeclareLaunchArgument("backend_port", default_value="8003"),
            DeclareLaunchArgument("backend_timeout_s", default_value="62.0"),
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            DeclareLaunchArgument("enable_replan_gate", default_value="true"),
            DeclareLaunchArgument("replan_dist_m", default_value="0.4"),
            DeclareLaunchArgument("max_plan_age_s", default_value="20.0"),
            DeclareLaunchArgument("enable_vlm_plan_pub", default_value="true"),
            OpaqueFunction(function=_build_actions),
        ]
    )
