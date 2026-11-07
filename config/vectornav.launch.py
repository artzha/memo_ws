"""Launch both VectorNav nodes with this workspace's vectornav.yaml."""
from pathlib import Path

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    parameters = str(Path(__file__).resolve().with_name("vectornav.yaml"))
    return LaunchDescription([
        Node(package="vectornav", executable="vectornav", name="vectornav",
             parameters=[parameters], output="screen"),
        Node(package="vectornav", executable="vn_sensor_msgs", name="vn_sensor_msgs",
             parameters=[parameters], output="screen"),
    ])
