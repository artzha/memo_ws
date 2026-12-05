"""Record, label, and compare supervised navigation trials without sending robot goals."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
from typing import Any
from urllib.request import urlopen

from .settings import DASHBOARD_PORT, MEMO_POLICY_PORT, POLICY_PORT


GOAL_STATUS_SUCCEEDED: int = 4
GOAL_STATUS_CANCELED: int = 5
GOAL_STATUS_ABORTED: int = 6
TERMINAL_GOAL_STATUSES: frozenset[int] = frozenset(
    (GOAL_STATUS_SUCCEEDED, GOAL_STATUS_CANCELED, GOAL_STATUS_ABORTED)
)


def local_json(port: int, path: str) -> dict[str, Any]:
    """Fetch a JSON document from a loopback service port."""
    with urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as response:
        return json.load(response)


def active_policy(stock_memo: bool) -> dict[str, str]:
    """Inspect the running dashboard and policy endpoints to identify the active trial arm."""
    namespace = "/memo"
    cadence = "continuous"
    if stock_memo:
        provider = "memo"
        profile: dict[str, Any] = {}
    else:
        profile = local_json(DASHBOARD_PORT, "/navagent/profile")
        provider = str(profile["provider"])

    health_port = MEMO_POLICY_PORT if provider == "memo" else POLICY_PORT
    health = local_json(health_port, "/health")
    if provider == "memo":
        model = str(health["checkpoint"])
    else:
        model = str(health["model"])
        if (provider, profile["model"]) != (health["provider"], model):
            raise ValueError("The active dashboard and policy disagree on the selected model.")
    info: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "namespace": namespace,
        "cadence": cadence,
    }
    if isinstance(health.get("trajectory_log"), str) and health["trajectory_log"]:
        info["trajectory_log"] = health["trajectory_log"]
    if isinstance(health.get("reasoning_effort"), str) and health["reasoning_effort"]:
        info["reasoning_effort"] = health["reasoning_effort"]
    return info


def record(args: argparse.Namespace) -> None:
    """Write ``trial.json`` and exec ``ros2 bag record`` into a new trial directory."""
    ros = shutil.which("ros2")
    if not ros:
        raise ValueError("Run the trial recorder inside the sourced ROS deployment.")
    policy = active_policy(args.stock_memo)
    namespace = policy["namespace"]
    topics = [
        "/camera/rgb/image_raw/compressed",
        "/camera/rgb/camera_info",
        "/odometry",
        "/tf",
        "/tf_static",
        "/phone/gps_heading",
        "/scan",
        "/navigation/mission_status",
        "/navigation/cmd_vel",
        "/cmd_vel",
        "/autonomy_arbiter/enabled",
        "/reset_nav_goals",
        *(
            f"{namespace}/{suffix}"
            for suffix in (
                "task",
                "preferences_state",
                "status",
                "plan",
                "vlm_plan",
                "plan_image/compressed",
                "motion_plan/_action/status",
            )
        ),
    ]
    args.trial.mkdir(parents=True, exist_ok=False)
    manifest = {"course": args.course, "robot": args.robot, **policy}
    (args.trial / "trial.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Hand over process control so ros2 bag handles SIGINT and flushes the MCAP index cleanly.
    os.execv(
        ros,
        [
            ros,
            "bag",
            "record",
            "--storage",
            "mcap",
            "-o",
            str(args.trial / "bag"),
            "--include-hidden-topics",
            "--topics",
            *topics,
        ],
    )


def label(args: argparse.Namespace) -> None:
    """Record operator-observed outcome and intervention count for a completed trial."""
    if args.interventions < 0:
        raise ValueError("Supply a nonnegative number of operator interventions.")
    if not (args.trial / "trial.json").is_file():
        raise ValueError("Choose a recorded NavAgent trial directory.")
    result = {"outcome": args.outcome, "interventions": args.interventions}
    (args.trial / "outcome.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


@dataclass
class _BagMetrics:
    distance: float = 0.0
    odom_samples: int = 0
    last_position: tuple[tuple[str, str], tuple[float, float]] | None = None
    plans: int = 0
    cache_hits: int = 0
    live_plans: int = 0
    latencies: list[float] = field(default_factory=list)
    model_latencies: list[float] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    has_token_usage: bool = False
    cost_usd: float = 0.0
    priced_plans: int = 0
    unpriced_plans: int = 0
    served_models: set[str] = field(default_factory=set)
    terminal_statuses: dict[bytes, int] = field(default_factory=dict)
    routes: dict[int, tuple[int, int]] = field(default_factory=dict)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def _update_status_metrics(
    metrics: _BagMetrics,
    message: Any,
    manifest: dict[str, Any],
    trial: Path,
) -> None:
    entry = json.loads(message.data)
    for key in ("provider", "model"):
        if key in entry and entry[key] != manifest[key]:
            raise ValueError(f"{trial}: model identity changed within the recording.")
    if entry.get("served_model"):
        metrics.served_models.add(entry["served_model"])
    metrics.plans += 1
    is_cache_hit = bool(entry.get("cache_hit"))
    if is_cache_hit:
        metrics.cache_hits += 1
    else:
        metrics.live_plans += 1
    latency = entry.get("inference_ms")
    if isinstance(latency, (int, float)) and not isinstance(latency, bool) and math.isfinite(latency):
        metrics.latencies.append(float(latency))
    model_ms = entry.get("model_ms")
    if isinstance(model_ms, (int, float)) and not isinstance(model_ms, bool) and math.isfinite(model_ms):
        metrics.model_latencies.append(float(model_ms))

    usage = entry.get("usage") if isinstance(entry.get("usage"), dict) else None
    if usage is not None or any(
        isinstance(entry.get(k), (int, float)) and not isinstance(entry.get(k), bool)
        for k in ("input_tokens", "output_tokens", "total_tokens")
    ):
        src = usage if usage is not None else entry
        metrics.has_token_usage = True
        for field_name in (
            "input_tokens",
            "output_tokens",
            "cached_tokens",
            "cache_write_tokens",
            "reasoning_tokens",
            "total_tokens",
        ):
            val = src.get(field_name)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                setattr(metrics, field_name, getattr(metrics, field_name) + int(val))

    cost = entry.get("cost_usd")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and math.isfinite(cost):
        metrics.cost_usd += float(cost)
        metrics.priced_plans += 1
    elif not is_cache_hit and (usage is not None or "cost_usd" in entry):
        metrics.unpriced_plans += 1


def _update_action_metrics(metrics: _BagMetrics, message: Any) -> None:
    for state in message.status_list:
        if state.status in TERMINAL_GOAL_STATUSES:
            metrics.terminal_statuses[bytes(state.goal_info.goal_id.uuid)] = state.status


def _update_mission_metrics(metrics: _BagMetrics, message: Any) -> None:
    if not message.goals.data:
        return
    # Each route replacement has a distinct mission ID; keep peak progress before Clear/Reset.
    previous_reached, _ = metrics.routes.get(message.mission_id, (0, 0))
    metrics.routes[message.mission_id] = (
        max(previous_reached, len(message.goals_reached.data)),
        len(message.goals.data),
    )


def _update_odom_metrics(metrics: _BagMetrics, message: Any) -> None:
    pt = message.pose.pose.position
    if not math.isfinite(pt.x) or not math.isfinite(pt.y):
        metrics.last_position = None
        return
    xy = (float(pt.x), float(pt.y))
    frame = (message.header.frame_id, message.child_frame_id)
    if metrics.last_position and metrics.last_position[0] == frame:
        metrics.distance += math.dist(metrics.last_position[1], xy)
    metrics.last_position = (frame, xy)
    metrics.odom_samples += 1


def summarize(trial: Path) -> dict[str, Any]:
    """Read a recorded trial MCAP and return one summary row dictionary."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    import yaml

    manifest = json.loads((trial / "trial.json").read_text(encoding="utf-8"))
    bag = trial / "bag"
    info = yaml.safe_load((bag / "metadata.yaml").read_text(encoding="utf-8"))["rosbag2_bagfile_information"]

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )

    status_topic = manifest["namespace"] + "/status"
    action_topic = manifest["namespace"] + "/motion_plan/_action/status"
    mission_topic = "/navigation/mission_status"
    watched_topics = (status_topic, action_topic, mission_topic, "/odometry")
    msg_types = {
        topic.name: get_message(topic.type)
        for topic in reader.get_all_topics_and_types()
        if topic.name in watched_topics
    }
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(watched_topics)))

    metrics = _BagMetrics()
    while reader.has_next():
        name, payload, _ = reader.read_next()
        message = deserialize_message(payload, msg_types[name])
        if name == status_topic:
            _update_status_metrics(metrics, message, manifest, trial)
        elif name == action_topic:
            _update_action_metrics(metrics, message)
        elif name == mission_topic:
            _update_mission_metrics(metrics, message)
        else:
            _update_odom_metrics(metrics, message)

    outcome_file = trial / "outcome.json"
    observed = (
        json.loads(outcome_file.read_text(encoding="utf-8"))
        if outcome_file.exists()
        else {"outcome": "unscored", "interventions": None}
    )
    reached, total = next(iter(metrics.routes.values())) if len(metrics.routes) == 1 else (None, None)
    terminal_values = list(metrics.terminal_statuses.values())
    return {
        "trial": str(trial),
        **manifest,
        **observed,
        "recorded_s": round(info["duration"]["nanoseconds"] / 1e9, 3),
        "odom_xy_m": round(metrics.distance, 3) if metrics.odom_samples >= 2 else None,
        "routes_observed": len(metrics.routes),
        "route_waypoints_reached": reached,
        "route_waypoints_total": total,
        "plans_published": metrics.plans,
        "live_plans": metrics.live_plans,
        "cache_hits": metrics.cache_hits,
        "actions_canceled": terminal_values.count(GOAL_STATUS_CANCELED),
        "actions_aborted": terminal_values.count(GOAL_STATUS_ABORTED),
        "median_inference_ms": round(statistics.median(metrics.latencies), 2) if metrics.latencies else None,
        "p95_inference_ms": (
            round(p95, 2) if (p95 := _percentile(metrics.latencies, 95.0)) is not None else None
        ),
        "mean_inference_ms": round(statistics.fmean(metrics.latencies), 2) if metrics.latencies else None,
        "total_inference_ms": round(sum(metrics.latencies), 2) if metrics.latencies else None,
        "median_model_ms": (
            round(statistics.median(metrics.model_latencies), 2) if metrics.model_latencies else None
        ),
        "input_tokens": metrics.input_tokens if metrics.has_token_usage else None,
        "output_tokens": metrics.output_tokens if metrics.has_token_usage else None,
        "cached_tokens": metrics.cached_tokens if metrics.has_token_usage else None,
        "cache_write_tokens": metrics.cache_write_tokens if metrics.has_token_usage else None,
        "reasoning_tokens": metrics.reasoning_tokens if metrics.has_token_usage else None,
        "total_tokens": metrics.total_tokens if metrics.has_token_usage else None,
        "total_cost_usd": round(metrics.cost_usd, 6) if metrics.priced_plans else None,
        "unpriced_plans": metrics.unpriced_plans,
        "served_models": ",".join(sorted(metrics.served_models)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("record", help="start one MCAP recording; Ctrl-C ends the trial")
    start.add_argument("trial", type=Path, help="new trial directory")
    start.add_argument("--course", required=True, help="stable identifier for route, instruction and criterion")
    start.add_argument("--robot", required=True, help="robot identifier")
    start.add_argument("--stock-memo", action="store_true", help="record the stock native MEMO deployment")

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
            writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        parser.exit(1, f"NavAgent trial: {exc}\n")


if __name__ == "__main__":
    main()
