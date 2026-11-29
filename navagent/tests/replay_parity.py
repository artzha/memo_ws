"""Replay recorded sensors through both ROS launch files with identical offline policies.

Run inside the sourced MEMO container using an isolated ROS domain and networking
restricted to loopback. Pass the MCAP bag directory as the first argument.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import rclpy
import rosbag2_py
import yaml
from ament_index_python.packages import get_package_share_directory
from amrl_msgs.action import MemoMotionPlan
from geometry_msgs.msg import PoseStamped
from memo_deployment.edgellm_server import decode_request
from nav_msgs.msg import Path as RosPath
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.serialization import deserialize_message
from rosgraph_msgs.msg import Clock
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage


RGB = "/camera/rgb/image_raw/compressed"
INFO = "/camera/rgb/camera_info"
GPS = "/phone/gps_heading"
TOPICS = [RGB, INFO, GPS, "/odometry", "/tf_static", "/tf"]
NAMES = ["memo", "navagent"]
PREDICTION = [[0.08*i, 0.001*i*i, -0.002*i, 0.01*i] for i in range(1, 17)]


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def read_segment(bag):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    classes = {item.name: get_message(item.type) for item in reader.get_all_topics_and_types() if item.name in TOPICS}
    reader.set_filter(rosbag2_py.StorageFilter(topics=TOPICS))
    # The November field recording predates the added accuracy submessage. Decode
    # its known Header + four double fields if the installed ROS type is newer.
    legacy_gps = any(item.topic_type == "amrl_msgs/msg/GPSMsg" and
                     item.encoded_message_definition.split("====")[0].strip().endswith("float64 heading")
                     for item in reader.get_all_message_definitions())
    segment = defaultdict(list)
    start = None
    while reader.has_next():
        name, data, recorded = reader.read_next()
        if start is None:
            start = recorded
        if recorded - start > 8 * 10**9:
            break
        if name == GPS and legacy_gps and "accuracy" in classes[GPS].get_fields_and_field_types():
            from std_msgs.msg import Header
            msg = classes[GPS]()
            msg.header = deserialize_message(data[:-32], Header)
            msg.latitude, msg.longitude, msg.altitude, msg.heading = struct.unpack(
                "<dddd" if data[1] == 1 else ">dddd", data[-32:])
        else:
            msg = deserialize_message(data, classes[name])
        segment[name].append(msg)
    for name in TOPICS:
        if not segment[name]:
            raise ValueError(f"bag is missing required replay data on {name}")
    return classes, segment


def fixed_policy(port, captured, *, identity):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, payload):
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            assert self.path == "/health"
            self.reply({"ok": True, "max_views": 4, "state_horizon": 16, "dt": 0.2,
                        "goal_points": 5, "goal_spacing_m": 8.0, "image_resolution": [256, 416]})

        def do_POST(self):
            assert self.path == "/plan"
            captured.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply({"waypoints": PREDICTION,
                        "timing": {"model_ms": 1.0, **identity}})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def stop_process(process):
    if process.poll() is None:
        # ros2 launch forwards this signal to its children exactly once.
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def replay(node, classes, segment):
    transient = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pubs = {name: node.create_publisher(cls, name, transient if name == "/tf_static" else 100)
            for name, cls in classes.items()}
    clock = node.create_publisher(Clock, "/clock", 1)
    wait_until(node, lambda: all(p.get_subscription_count() >= 2 for p in pubs.values()), "sensor subscribers")
    target = segment[RGB][-8].header.stamp
    clock.publish(Clock(clock=target))
    # Supply stamped odometry and transforms first, as live lookup needs samples
    # bracketing each image. Fixed ROS time makes both action requests identical.
    static = {tf.child_frame_id: tf for msg in segment["/tf_static"] for tf in msg.transforms}
    pubs["/tf_static"].publish(TFMessage(transforms=list(static.values())))
    for name in ("/tf", "/odometry"):
        for i, msg in enumerate(segment[name]):
            pubs[name].publish(msg)
            if i % 10 == 0:
                time.sleep(0.01)
    gps_at_image = [msg for msg in segment[GPS] if stamp_ns(msg.header.stamp) <= stamp_ns(target)]
    pubs[GPS].publish(max(gps_at_image, key=lambda msg: stamp_ns(msg.header.stamp)))
    pubs[INFO].publish(segment[INFO][-1])
    time.sleep(0.25)
    # Use only the four actual captured messages nearest this history grid. This
    # removes executor timing as a source of differences between the two policies.
    stamps = np.array([stamp_ns(msg.header.stamp) for msg in segment[RGB]], dtype=np.int64)
    for offset in (3, 2, 1, 0):
        index = np.abs(stamps - (stamp_ns(target) - offset * 10**9)).argmin()
        assert abs(int(stamps[index]) - (stamp_ns(target) - offset * 10**9)) < 0.5e9
        pubs[RGB].publish(segment[RGB][index])
        time.sleep(0.12)
    clock.publish(Clock(clock=target))
    return target


def wait_until(node, done, label, timeout_s=30):
    deadline = time.monotonic() + timeout_s
    while not done():
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {label}")
        rclpy.spin_once(node, timeout_sec=0.05)


def run_test(bag):
    if any(name != "lo" for _, name in socket.if_nameindex()):
        raise RuntimeError("Run this sensor replay inside a container started with --network none")
    classes, segment = read_segment(bag)
    calls = {name: [] for name in NAMES}
    received = {name: {} for name in NAMES}
    rclpy.init()
    with ExitStack() as stack:
        stack.callback(rclpy.shutdown)
        node = rclpy.create_node("test_recorded_policy_parity")
        stack.callback(node.destroy_node)
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for name, port in zip(NAMES, (8001, 8003)):
            identity = {}
            if name == "navagent":
                identity = {"provider": "openai", "model": "fixture-checkpoint", "turn_ms": [1.0]}
            server = fixed_policy(port, calls[name], identity=identity)
            stack.callback(server.server_close)
            stack.callback(server.shutdown)
        config = Path(get_package_share_directory("memo_deployment")) / "config/motion_planner.yaml"
        reference = yaml.safe_load(config.read_text())
        reference["/**"]["ros__parameters"]["use_sim_time"] = True
        test_config = scratch / "reference.yaml"
        test_config.write_text(yaml.safe_dump(reference))
        sibling_launch = Path(__file__).resolve().parents[1] / "launch/motion_planner.launch.py"
        commands = [["ros2", "launch", "memo_deployment", "motion_planner.launch.py", f"config:={test_config}"],
                    ["ros2", "launch", str(sibling_launch), "use_sim_time:=true"]]
        for command in commands:
            process = subprocess.Popen(command, start_new_session=True)
            stack.callback(stop_process, process)
        clients = {}
        for name in NAMES:
            for topic, cls in (("status", String), ("ui_frame", String), ("plan", RosPath),
                               ("plan_image/compressed", CompressedImage)):
                node.create_subscription(cls, f"/{name}/{topic}",
                                         lambda msg, n=name, t=topic: received[n].update({t: msg}), 10)
            clients[name] = ActionClient(node, MemoMotionPlan, f"/{name}/motion_plan")
            if not clients[name].wait_for_server(timeout_sec=45):
                raise TimeoutError(f"missing /{name}/motion_plan")
        target = replay(node, classes, segment)
        request = MemoMotionPlan.Goal()
        request.stamp = target
        request.task = "Follow the path\nPreference: keep left"
        request.goal.header.frame_id = request.route.header.frame_id = "base_footprint"
        for x, y in ((-16., -3.), (-8., -1.), (0., 0.), (8., 1.), (16., 3.)):
            pose = PoseStamped()
            pose.header.frame_id = "base_footprint"
            pose.pose.position.x, pose.pose.position.y = x, y
            pose.pose.orientation.w = 1.0
            request.route.poses.append(pose)
        request.goal = request.route.poses[-1]
        results = []
        for name in NAMES:
            send = clients[name].send_goal_async(request)
            wait_until(node, send.done, f"{name} goal")
            assert send.result().accepted
            pending = send.result().get_result_async()
            wait_until(node, pending.done, f"{name} result")
            result = pending.result()
            assert result.status == 4, f"{name} returned action status {result.status}"
            results.append(result.result)
        wait_until(node, lambda: all(len(values) == 4 for values in received.values()), "published outputs")
        assert len(calls["memo"]) == len(calls["navagent"]) == 1
        assert calls["memo"] == calls["navagent"], "serialized policy inputs differ"
        views, task, goal, past, demo, states = decode_request(calls["memo"][0])
        assert len(views) == 4 and all(img.shape == (256, 416, 3) for img in views)
        assert task == request.task and goal.shape == (5, 2) and past.shape == (16, 4) and demo is None
        assert states.shape == (4, 5) and np.allclose(states[-1], 0) and np.all(np.diff(states[:, 0]) > 0)
        a, b = results
        assert a.image_stamp == b.image_stamp == target and a.image_pose == b.image_pose
        assert a.plan == b.plan and len(a.plan.poses) == 16 and a.plan.header.frame_id == "base_link"
        for result, name in zip(results, NAMES):
            assert received[name]["plan"] == result.plan and result.inference_ms >= 0
        for topic in ("status", "ui_frame"):
            data = [json.loads(received[n][topic].data) for n in NAMES]
            assert data[1].pop("provider") == "openai"
            assert data[1].pop("model") == "fixture-checkpoint"
            assert data[1].pop("turn_ms") == [1.0]
            for payload in data:
                assert payload["goal_xy"] == goal.tolist()
                assert payload["past_poses"] == past.tolist()
                assert payload["waypoints"] == PREDICTION
                assert payload["pose_dt_s"] == 0.2
                for key in ("total_ms", "inference_ms", "round_trip_ms"):
                    assert payload.pop(key) >= 0
            differences = [key for key in data[0].keys() | data[1].keys() if data[0].get(key) != data[1].get(key)]
            assert not differences, f"published {topic} differs in {differences}"
        assert received["memo"]["plan_image/compressed"] == received["navagent"]["plan_image/compressed"]
        print(f"PASS: four recorded views, full input bytes, 16 poses, JPEG and ROS outputs at "
              f"{target.sec}.{target.nanosec:09d}; model identity and timing verified on status and UI", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag")
    run_test(parser.parse_args().bag)
