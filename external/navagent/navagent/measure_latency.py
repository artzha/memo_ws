"""Measure camera-to-receipt plan latency on a live Spot sensor clock."""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Any

from .settings import MEMO_ACTION_NAME
from .tools import ACTION_HORIZON


DEFAULT_MAX_AGE_S: float = 1.5
FUTURE_CLOCK_SLACK_S: float = -0.1


def _wait_for_future(
    node: Any,
    future: Any,
    *,
    deadline: float,
    sample_index: int,
    timeout_s: float,
) -> Any:
    import rclpy

    rclpy.spin_until_future_complete(node, future, timeout_sec=max(0.0, deadline - time.monotonic()))
    if not future.done():
        raise TimeoutError(f"sample {sample_index} exceeded {timeout_s:g} s")
    return future.result()


def measure(args: argparse.Namespace) -> int:
    """Send sequential planning actions without commanding motion and report latencies."""
    import rclpy
    from action_msgs.msg import GoalStatus
    from amrl_msgs.action import MemoMotionPlan
    from rclpy.action import ActionClient
    from rclpy.clock import Clock, ClockType

    rclpy.init(args=[])
    node = rclpy.create_node("navagent_planner_latency")
    client = ActionClient(node, MemoMotionPlan, args.action)
    # Physical graph_navigation control ticks use rclcpp::Clock().now().
    clock = Clock(clock_type=ClockType.SYSTEM_TIME)
    try:
        if not client.wait_for_server(timeout_sec=args.timeout):
            raise RuntimeError(f"{args.action} is unavailable")
        goal = MemoMotionPlan.Goal()
        goal.task = args.task
        goal.goal.header.frame_id = "base_link"
        goal.goal.pose.position.x = 8.0
        goal.goal.pose.orientation.w = 1.0

        all_fresh = True
        for sample_index in range(1, args.samples + 1):
            start = time.monotonic()
            deadline = start + args.timeout
            handle = _wait_for_future(
                node,
                client.send_goal_async(goal),
                deadline=deadline,
                sample_index=sample_index,
                timeout_s=args.timeout,
            )
            if not handle.accepted:
                raise RuntimeError(f"sample {sample_index} was rejected by the planner")
            try:
                reply = _wait_for_future(
                    node,
                    handle.get_result_async(),
                    deadline=deadline,
                    sample_index=sample_index,
                    timeout_s=args.timeout,
                )
            except (TimeoutError, KeyboardInterrupt):
                handle.cancel_goal_async()
                raise

            received_ns = clock.now().nanoseconds
            if reply.status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError(f"sample {sample_index} did not succeed (action status {reply.status})")
            result = reply.result
            stamp = result.image_stamp
            if len(result.plan.poses) != ACTION_HORIZON or result.plan.header.stamp != stamp:
                raise RuntimeError(f"sample {sample_index} has an invalid or inconsistently stamped horizon")

            age = (received_ns - stamp.sec * 10**9 - stamp.nanosec) * 1e-9
            fresh = FUTURE_CLOCK_SLACK_S <= age <= args.max_age
            all_fresh &= fresh
            status = "fresh" if fresh else ("future stamp" if age < 0 else "stale")
            print(
                f"sample {sample_index}: camera-to-receipt {age:.3f} s ({status}, limit {args.max_age:g} s), "
                f"request round trip {time.monotonic() - start:.3f} s, inference {result.inference_ms:.1f} ms",
                flush=True,
            )
        return 0 if all_fresh else 1
    finally:
        client.destroy()
        node.destroy_node()
        rclpy.try_shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Request NavAgent plans without commanding motion and measure "
            "camera-to-receipt latency on the live robot clock."
        )
    )
    parser.add_argument("--action", default=MEMO_ACTION_NAME, help=f"action name (default {MEMO_ACTION_NAME})")
    parser.add_argument("--samples", type=int, default=1, help="sequential planner requests (default 1)")
    parser.add_argument("--timeout", type=float, default=60.0, help="server wait and per-request deadline, s")
    parser.add_argument("--max-age", type=float, default=DEFAULT_MAX_AGE_S, help="image-age limit, s")
    parser.add_argument("--task", default="", help="optional instruction accompanying an 8 m forward hint")
    args = parser.parse_args()
    if args.samples < 1 or any(not math.isfinite(val) or val <= 0 for val in (args.timeout, args.max_age)):
        parser.error("--samples, --timeout and --max-age must be positive and finite")
    try:
        return measure(args)
    except (ImportError, RuntimeError, TimeoutError) as exc:
        print(f"NavAgent latency probe: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
