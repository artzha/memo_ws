"""Publish and replay VLM plans and thinking traces as amrl_msgs/ForesightPlannerMsg."""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

from .settings import VLM_PLAN_TOPIC


logger = logging.getLogger(__name__)


def stamp_to_ms(sec: int, nanosec: int) -> int:
    """Convert a ROS ``Time`` stamp into integer milliseconds for robust correlation."""
    return round((sec + nanosec * 1e-9) * 1000.0)


def float_stamp_to_ms(stamp_s: float) -> int:
    """Convert a floating-point ROS timestamp in seconds into integer milliseconds."""
    return round(float(stamp_s) * 1000.0)


@dataclass
class PendingPlan:
    """Partially correlated messages sharing a single observation timestamp."""

    stamp_ms: int
    created_at: float
    path: Any = None
    status: dict[str, Any] | None = None
    image: Any = None


class PlanCorrelator:
    """Correlate ``/memo/plan``, ``/memo/status``, and ``/memo/plan_image/compressed``."""

    def __init__(self, *, image_grace_s: float = 0.5, max_age_s: float = 30.0) -> None:
        self.image_grace_s = image_grace_s
        self.max_age_s = max_age_s
        self._pending: dict[int, PendingPlan] = {}

    def _entry(self, stamp_ms: int, now: float) -> PendingPlan:
        entry = self._pending.get(stamp_ms)
        if entry is None:
            entry = PendingPlan(stamp_ms=stamp_ms, created_at=now)
            self._pending[stamp_ms] = entry
        return entry

    def add_path(self, stamp_ms: int, path: Any, *, now: float | None = None) -> None:
        self._entry(stamp_ms, time.monotonic() if now is None else now).path = path

    def add_status(self, stamp_ms: int, status: dict[str, Any], *, now: float | None = None) -> None:
        self._entry(stamp_ms, time.monotonic() if now is None else now).status = status

    def add_image(self, stamp_ms: int, image: Any, *, now: float | None = None) -> None:
        self._entry(stamp_ms, time.monotonic() if now is None else now).image = image

    def pop_ready(self, *, now: float | None = None) -> list[PendingPlan]:
        """Return correlated plans ready to publish and prune stale partial entries."""
        current = time.monotonic() if now is None else now
        ready: list[PendingPlan] = []
        expired: list[int] = []
        for stamp_ms, entry in list(self._pending.items()):
            has_core = entry.path is not None and entry.status is not None
            if has_core and (entry.image is not None or current - entry.created_at >= self.image_grace_s):
                ready.append(self._pending.pop(stamp_ms))
            elif current - entry.created_at >= self.max_age_s:
                expired.append(stamp_ms)
        for stamp_ms in expired:
            self._pending.pop(stamp_ms, None)
        ready.sort(key=lambda item: item.stamp_ms)
        return ready


def build_reason_json(status: dict[str, Any]) -> str:
    """Serialize compact non-image provenance and telemetry metadata for ``ForesightPlannerMsg.reason``."""
    summary = {
        key: status[key]
        for key in (
            "provider",
            "model",
            "served_model",
            "reasoning_effort",
            "inference_ms",
            "total_ms",
            "model_ms",
            "provider_ms",
            "server_ms",
            "preprocess_ms",
            "turn_ms",
            "model_turns",
            "cache_hit",
            "query_hash",
            "usage",
            "input_tokens",
            "output_tokens",
            "cached_tokens",
            "cache_write_tokens",
            "reasoning_tokens",
            "total_tokens",
            "cost_usd",
            "cached_cost_usd",
            "task",
            "status",
            "error_type",
        )
        if key in status and status[key] is not None
    }
    return json.dumps(summary, allow_nan=False)


def build_foresight_msg(
    *,
    path: Any,
    status: dict[str, Any],
    reflection_id: int,
    image: Any = None,
    verdict: bool = True,
) -> Any:
    """Construct an ``amrl_msgs/msg/ForesightPlannerMsg`` from correlated ROS outputs."""
    from amrl_msgs.msg import ForesightPlannerMsg

    msg = ForesightPlannerMsg()
    msg.header = path.header
    msg.path = path
    msg.reflection_id = int(reflection_id)
    msg.verdict.data = bool(verdict)
    msg.reason.data = build_reason_json(status)
    msg.thinking_text.data = str(status.get("thinking_text") or "")
    msg.motion_text.data = str(status.get("motion_text") or "")
    msg.critic_text.data = ""
    if image is not None:
        msg.motion_image = image
    if hasattr(msg, "goal_command"):
        msg.goal_command.data = str(status.get("task") or "")
    return msg


def _extract_latest_view_bytes(record: dict[str, Any]) -> tuple[bytes, str] | None:
    """Extract the newest RGB view from a JSONL trajectory record, if logged."""
    trajectory = record.get("agent_trajectory")
    if not isinstance(trajectory, dict):
        return None
    initial = trajectory.get("initial_input")
    if not isinstance(initial, list) or not initial:
        return None
    first = initial[0]
    content = first.get("content") if isinstance(first, dict) else None
    if not isinstance(content, list):
        return None

    encoded_b64: str | None = None
    mime_type = "image/png"
    for block in reversed(content):
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "image":
            if isinstance(block.get("data"), str):
                encoded_b64 = block["data"]
                mime_type = str(block.get("mime_type") or mime_type)
                break
            source = block.get("source")
            if isinstance(source, dict) and isinstance(source.get("data"), str):
                encoded_b64 = source["data"]
                mime_type = str(source.get("media_type") or mime_type)
                break
        elif block_type == "input_image" and isinstance(block.get("image_url"), str):
            url = block["image_url"]
            if url.startswith("data:") and "," in url:
                header, encoded_b64 = url.split(",", 1)
                mime_type = header[5:].split(";", 1)[0] or mime_type
                break
    if not encoded_b64:
        return None
    try:
        raw = base64.b64decode(encoded_b64)
    except (ValueError, TypeError):
        return None
    img_format = mime_type.split("/")[-1] if "/" in mime_type else "png"
    return raw, img_format


def record_to_foresight_msg(
    record: dict[str, Any],
    *,
    reflection_id: int,
    frame_id: str = "base_footprint",
) -> Any:
    """Reconstruct a ``ForesightPlannerMsg`` directly from a saved JSONL log record."""
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path as RosPath
    from sensor_msgs.msg import CompressedImage

    unix_time = float(record.get("unix_time") or time.time())
    sec = int(unix_time)
    nanosec = int(round((unix_time - sec) * 1e9))

    path = RosPath()
    path.header.frame_id = frame_id
    path.header.stamp.sec = sec
    path.header.stamp.nanosec = nanosec

    for waypoint in record.get("waypoints") or []:
        if not isinstance(waypoint, list) or len(waypoint) != 4:
            continue
        x, y, z, yaw = (float(v) for v in waypoint)
        pose = PoseStamped()
        pose.header = path.header
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = z
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)
        path.poses.append(pose)

    image_msg = None
    extracted = _extract_latest_view_bytes(record)
    if extracted is not None:
        raw_bytes, img_format = extracted
        image_msg = CompressedImage()
        image_msg.header = path.header
        image_msg.format = img_format
        image_msg.data = list(raw_bytes)

    status_payload: dict[str, Any] = {
        **record,
        **(record.get("timing") if isinstance(record.get("timing"), dict) else {}),
    }
    return build_foresight_msg(
        path=path,
        status=status_payload,
        reflection_id=reflection_id,
        image=image_msg,
        verdict=record.get("status") == "ok",
    )


def run_bridge(
    *,
    namespace: str,
    output_topic: str,
    image_grace_s: float = 0.5,
) -> None:
    """Run the live ROS 2 node publishing ``ForesightPlannerMsg`` for every MEMO/NavAgent plan."""
    import rclpy
    from amrl_msgs.msg import ForesightPlannerMsg
    from nav_msgs.msg import Path as RosPath
    from rclpy.node import Node
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String

    ns = namespace.rstrip("/")

    class VlmPlanBridgeNode(Node):
        def __init__(self) -> None:
            super().__init__("navagent_vlm_plan_publisher")
            self._correlator = PlanCorrelator(image_grace_s=image_grace_s)
            self._seq = 0
            self._pub = self.create_publisher(ForesightPlannerMsg, output_topic, 10)
            self.create_subscription(RosPath, f"{ns}/plan", self._on_plan, 10)
            self.create_subscription(String, f"{ns}/status", self._on_status, 10)
            self.create_subscription(
                CompressedImage,
                f"{ns}/plan_image/compressed",
                self._on_image,
                10,
            )
            self.create_timer(0.1, self._flush)
            self.get_logger().info(
                f"Bridging {ns}/{{plan,status,plan_image/compressed}} -> {output_topic} "
                "(amrl_msgs/ForesightPlannerMsg)"
            )

        def _on_plan(self, msg: RosPath) -> None:
            self._correlator.add_path(stamp_to_ms(msg.header.stamp.sec, msg.header.stamp.nanosec), msg)
            self._flush()

        def _on_status(self, msg: String) -> None:
            try:
                payload = json.loads(msg.data)
            except json.JSONDecodeError:
                return
            if not isinstance(payload, dict) or "image_stamp" not in payload:
                return
            self._correlator.add_status(float_stamp_to_ms(payload["image_stamp"]), payload)
            self._flush()

        def _on_image(self, msg: CompressedImage) -> None:
            self._correlator.add_image(stamp_to_ms(msg.header.stamp.sec, msg.header.stamp.nanosec), msg)
            self._flush()

        def _flush(self) -> None:
            for item in self._correlator.pop_ready():
                self._seq += 1
                assert item.status is not None
                out = build_foresight_msg(
                    path=item.path,
                    status=item.status,
                    reflection_id=self._seq,
                    image=item.image,
                )
                self._pub.publish(out)

    rclpy.init()
    node = VlmPlanBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def run_replay(
    *,
    jsonl_path: Path,
    topic: str,
    rate_hz: float,
    frame_id: str,
) -> None:
    """Replay saved JSONL VLM queries onto a ROS 2 ``ForesightPlannerMsg`` topic."""
    import rclpy
    from amrl_msgs.msg import ForesightPlannerMsg

    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))

    if not records:
        logger.warning("No records found in %s", jsonl_path)
        return

    rclpy.init()
    node = rclpy.create_node("navagent_vlm_plan_replay")
    pub = node.create_publisher(ForesightPlannerMsg, topic, 10)
    period_s = 1.0 / rate_hz if rate_hz > 0 else 0.0
    try:
        for idx, record in enumerate(records, start=1):
            msg = record_to_foresight_msg(record, reflection_id=idx, frame_id=frame_id)
            pub.publish(msg)
            logger.info(
                "Published record %d/%d (%s) to %s",
                idx,
                len(records),
                record.get("status", "unknown"),
                topic,
            )
            if period_s > 0 and idx < len(records):
                time.sleep(period_s)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")

    bridge = sub.add_parser("bridge", help="publish ForesightPlannerMsg live from /memo/* topics")
    bridge.add_argument("--namespace", default="/memo", help="planner topic namespace (default: /memo)")
    bridge.add_argument("--output-topic", default=VLM_PLAN_TOPIC, help="output ForesightPlannerMsg topic")
    bridge.add_argument("--image-grace", type=float, default=0.5, help="seconds to wait for plan image")

    replay = sub.add_parser("replay", help="replay a saved JSONL VLM query log onto ROS 2")
    replay.add_argument("jsonl", type=Path, help="path to a data/navagent/trajectories/*.jsonl log")
    replay.add_argument("--topic", default=VLM_PLAN_TOPIC, help="target ForesightPlannerMsg topic")
    replay.add_argument("--rate", type=float, default=1.0, help="publish rate in Hz (default: 1.0)")
    replay.add_argument("--frame-id", default="base_footprint", help="Header frame_id for replayed paths")

    args = parser.parse_args()
    if args.command == "replay":
        run_replay(jsonl_path=args.jsonl, topic=args.topic, rate_hz=args.rate, frame_id=args.frame_id)
    else:
        run_bridge(
            namespace=getattr(args, "namespace", "/memo"),
            output_topic=getattr(args, "output_topic", VLM_PLAN_TOPIC),
            image_grace_s=getattr(args, "image_grace", 0.5),
        )


if __name__ == "__main__":
    main()
