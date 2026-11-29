"""Measure the age of NavAgent plans at caller receipt on a live Spot sensor clock."""

import argparse
import math
import sys
import time


def measure(args):
    import rclpy
    from action_msgs.msg import GoalStatus
    from amrl_msgs.action import MemoMotionPlan
    from rclpy.action import ActionClient
    from rclpy.clock import Clock, ClockType

    rclpy.init(args=[])
    node = rclpy.create_node("navagent_planner_latency")
    client = ActionClient(node, MemoMotionPlan, "/navagent/motion_plan")
    # The physical graph_navigation control tick uses rclcpp::Clock().now().
    clock = Clock(clock_type=ClockType.SYSTEM_TIME)
    try:
        if not client.wait_for_server(timeout_sec=args.timeout):
            raise RuntimeError("/navagent/motion_plan is unavailable")
        goal = MemoMotionPlan.Goal()
        goal.task = args.task
        goal.goal.header.frame_id = "base_link"
        goal.goal.pose.position.x = 8.0
        goal.goal.pose.orientation.w = 1.0
        all_fresh = True
        for i in range(args.samples):
            start = time.monotonic()
            deadline = start + args.timeout
            def wait(future):
                rclpy.spin_until_future_complete(node, future, timeout_sec=max(0.0, deadline - time.monotonic()))
                if not future.done():
                    raise TimeoutError(f"sample {i + 1} exceeded {args.timeout:g} s")
                return future.result()

            handle = wait(client.send_goal_async(goal))
            if not handle.accepted:
                raise RuntimeError(f"sample {i + 1} was rejected by the planner")
            try:
                reply = wait(handle.get_result_async())
            except (TimeoutError, KeyboardInterrupt):
                handle.cancel_goal_async()
                raise
            received_ns = clock.now().nanoseconds
            if reply.status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError(f"sample {i + 1} did not succeed (action status {reply.status})")
            result = reply.result
            stamp = result.image_stamp
            if len(result.plan.poses) != 16 or result.plan.header.stamp != stamp:
                raise RuntimeError(f"sample {i + 1} has an invalid or inconsistently stamped horizon")
            age = (received_ns - stamp.sec * 10**9 - stamp.nanosec) * 1e-9
            fresh = -0.1 <= age <= args.max_age
            all_fresh &= fresh
            status = "fresh" if fresh else ("future stamp" if age < 0 else "stale")
            print(f"sample {i + 1}: camera-to-receipt {age:.3f} s ({status}, limit {args.max_age:g} s), "
                  f"request round trip {time.monotonic() - start:.3f} s, inference {result.inference_ms:.1f} ms",
                  flush=True)
        return 0 if all_fresh else 1
    finally:
        client.destroy()
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description="Request NavAgent plans without commanding motion and measure "
                                                 "camera-to-receipt latency on the live robot clock.")
    parser.add_argument("--samples", type=int, default=1, help="number of sequential planner requests (default 1)")
    parser.add_argument("--timeout", type=float, default=5.0, help="server wait and per-request deadline, seconds")
    parser.add_argument("--max-age", type=float, default=1.5, help="controller image-age limit, seconds (default 1.5)")
    parser.add_argument("--task", default="", help="optional instruction accompanying an 8 m forward route hint")
    args = parser.parse_args()
    if args.samples < 1 or any(not math.isfinite(x) or x <= 0 for x in (args.timeout, args.max_age)):
        parser.error("--samples, --timeout and --max-age must be positive and finite")
    try:
        return measure(args)
    except (ImportError, RuntimeError, TimeoutError) as exc:
        print(f"NavAgent latency probe: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
