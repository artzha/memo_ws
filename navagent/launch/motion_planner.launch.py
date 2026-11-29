"""Run an independent MEMO ROS adapter for the NavAgent policy on loopback."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = Path(get_package_share_directory("memo_deployment")) / "config"
    topics = {
        "action_name": "/navagent/motion_plan",
        "plan_topic": "/navagent/plan",
        "plan_image_topic": "/navagent/plan_image/compressed",
        "status_topic": "/navagent/status",
        "ui_frame_topic": "/navagent/ui_frame",
        "preferences_topic": "/navagent/preferences",
        "preferences_state_topic": "/navagent/preferences_state",
    }
    return LaunchDescription([
        DeclareLaunchArgument("backend_port", default_value="8003"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        Node(package="memo_deployment", executable="motion_planner",
             name="navagent_motion_planner", output="screen",
             parameters=[str(config / "motion_planner.yaml"), str(config / "route_window.yaml"), {
                 **topics, "backend.type": "http", "backend.host": "127.0.0.1",
                 "backend.port": ParameterValue(LaunchConfiguration("backend_port"), value_type=int),
                 "backend.timeout_s": 62.0,
                 "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
             }]),
    ])
