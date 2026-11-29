"""Record and compare supervised navigation trials. These commands send no robot goals."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
from urllib.request import urlopen


def local_json(port, path):
    with urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as response:
        return json.load(response)


def active_policy(stock_memo):
    if stock_memo:
        provider, namespace, cadence = "memo", "/memo", "continuous"
    else:
        profile = local_json(10273, "/navagent/profile")
        provider, namespace, cadence = profile["provider"], "/navagent", "stop-and-go"
    health = local_json(8001 if provider == "memo" else 8003, "/health")
    if provider == "memo":
        model = health["checkpoint"]
    else:
        model = health["model"]
        if (provider, profile["model"]) != (health["provider"], model):
            raise ValueError("The active dashboard and policy disagree on the selected model.")
    return {"provider": provider, "model": model, "namespace": namespace, "cadence": cadence}


def record(args):
    ros = shutil.which("ros2")
    if not ros:
        raise ValueError("Run the trial recorder inside the sourced ROS deployment.")
    policy = active_policy(args.stock_memo)
    namespace = policy["namespace"]
    topics = [
        "/camera/rgb/image_raw/compressed", "/camera/rgb/camera_info", "/odometry",
        "/tf", "/tf_static", "/phone/gps_heading", "/scan", "/navigation/mission_status",
        "/navigation/cmd_vel", "/cmd_vel", "/autonomy_arbiter/enabled", "/reset_nav_goals",
        *(namespace + "/" + suffix for suffix in
          ("task", "preferences_state", "status", "plan", "motion_plan/_action/status")),
    ]
    args.trial.mkdir(parents=True, exist_ok=False)
    manifest = {"course": args.course, "robot": args.robot, **policy}
    (args.trial / "trial.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Let rosbag handle SIGINT and flush the index on operator stop.
    os.execv(ros, [ros, "bag", "record", "--storage", "mcap", "-o", str(args.trial / "bag"),
                   "--include-hidden-topics", "--topics", *topics])


def label(args):
    if args.interventions < 0:
        raise ValueError("Supply a nonnegative number of operator interventions.")
    if not (args.trial / "trial.json").is_file():
        raise ValueError("Choose a recorded NavAgent trial directory.")
    result = {"outcome": args.outcome, "interventions": args.interventions}
    (args.trial / "outcome.json").write_text(json.dumps(result, indent=2) + "\n")


def summarize(trial):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    import yaml

    manifest = json.loads((trial / "trial.json").read_text())
    bag = trial / "bag"
    info = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    status = manifest["namespace"] + "/status"
    action = manifest["namespace"] + "/motion_plan/_action/status"
    mission = "/navigation/mission_status"
    names = (status, action, mission, "/odometry")
    types = {topic.name: get_message(topic.type) for topic in reader.get_all_topics_and_types()
             if topic.name in names}
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(names)))
    last_position = None
    distance = 0.
    odom_samples = 0
    plans = 0
    latencies = []
    served_models = set()
    terminal = {}
    routes = {}
    while reader.has_next():
        name, payload, _ = reader.read_next()
        message = deserialize_message(payload, types[name])
        if name == status:
            entry = json.loads(message.data)
            for key in ("provider", "model"):
                if key in entry and entry[key] != manifest[key]:
                    raise ValueError(f"{trial}: model identity changed within the recording.")
            if entry.get("served_model"):
                served_models.add(entry["served_model"])
            plans += 1
            latency = entry.get("inference_ms")
            if isinstance(latency, (int, float)) and math.isfinite(latency):
                latencies.append(latency)
        elif name == action:
            for state in message.status_list:
                if state.status in (4, 5, 6):  # action_msgs/GoalStatus terminal states
                    terminal[bytes(state.goal_info.goal_id.uuid)] = state.status
        elif name == mission:
            if message.goals.data:
                # Each route replacement has a distinct mission ID. Keep the
                # best controller-reported progress before Clear or Reset.
                previous_reached, _ = routes.get(message.mission_id, (0, 0))
                routes[message.mission_id] = (max(previous_reached, len(message.goals_reached.data)),
                                              len(message.goals.data))
        else:
            pt = message.pose.pose.position
            if not math.isfinite(pt.x) or not math.isfinite(pt.y):
                last_position = None
                continue
            xy = (pt.x, pt.y)
            frame = (message.header.frame_id, message.child_frame_id)
            if last_position and last_position[0] == frame:
                distance += math.dist(last_position[1], xy)
            last_position = (frame, xy)
            odom_samples += 1
    outcome = trial / "outcome.json"
    observed = json.loads(outcome.read_text()) if outcome.exists() else {"outcome": "unscored", "interventions": None}
    reached, total = next(iter(routes.values())) if len(routes) == 1 else (None, None)
    return {"trial": str(trial), **manifest, **observed,
            "recorded_s": round(info["duration"]["nanoseconds"] / 1e9, 3),
            "odom_xy_m": round(distance, 3) if odom_samples >= 2 else None,
            "routes_observed": len(routes), "route_waypoints_reached": reached, "route_waypoints_total": total,
            "plans_published": plans, "actions_canceled": list(terminal.values()).count(5),
            "actions_aborted": list(terminal.values()).count(6),
            "median_inference_ms": round(statistics.median(latencies), 2) if latencies else None,
            "served_models": ",".join(sorted(served_models))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("record", help="start one MCAP recording; Ctrl-C ends the trial")
    start.add_argument("trial", type=Path, help="new trial directory")
    start.add_argument("--course", required=True, help="stable identifier for the route, instruction and success criterion")
    start.add_argument("--robot", required=True, help="robot identifier")
    start.add_argument("--stock-memo", action="store_true", help="record the original continuous MEMO deployment")
    finish = sub.add_parser("label", help="add the operator-observed result")
    finish.add_argument("trial", type=Path)
    finish.add_argument("--outcome", choices=("completed", "incomplete", "aborted"), required=True)
    finish.add_argument("--interventions", type=int, required=True)
    compare = sub.add_parser("compare", help="write one CSV row per recorded trial")
    compare.add_argument("trials", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "record":
            record(args)
        elif args.command == "label":
            label(args)
        else:
            rows = [summarize(trial) for trial in args.trials]
            writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        parser.exit(1, f"NavAgent trial: {exc}\n")


if __name__ == "__main__":
    main()
