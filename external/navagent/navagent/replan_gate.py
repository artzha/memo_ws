"""Action-level replan gate for /memo/motion_plan kept entirely inside external/navagent.

Sits transparently between stock ``graph_navigation`` and ``memo_deployment``'s
``motion_planner`` using the exact ``amrl_msgs/action/MemoMotionPlan`` interface:

- Allows one initial plan immediately when a new task or route starts.
- Suppresses repeat VLM queries while autonomy is disabled (idle).
- Holds replanning while the robot is still tracking an active plan (distance to
  the plan endpoint > ``replan_dist_m``) and waits for near-standstill before
  forwarding so ``motion_planner`` captures a fresh, motion-free camera frame.
- Expires an active plan after ``max_plan_age_s`` while autonomy is enabled so a
  blocked robot still replans.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import math
import threading
import time
from typing import Any


logger = logging.getLogger(__name__)


MissionKey = tuple[str, int, int]


def endpoint_xy_in_odom(image_pose: Any, last_plan_pose: Any) -> tuple[float, float]:
    """Transform the plan's final pose from image-time ``base_link`` into ``odom`` XY."""
    from memo_deployment.pose_utils import se3

    origin = image_pose.pose.position
    q = image_pose.pose.orientation
    local = last_plan_pose.pose.position
    T_odom_base = se3((origin.x, origin.y, origin.z), (q.x, q.y, q.z, q.w))
    point_odom = T_odom_base @ (float(local.x), float(local.y), float(local.z), 1.0)
    return (float(point_odom[0]), float(point_odom[1]))


def mission_key_from_goal(goal: Any) -> MissionKey:
    """Identify the active mission so task/route changes trigger immediate replanning."""
    task = (getattr(goal, "task", "") or "").strip()
    route = getattr(goal, "route", None)
    stamp = getattr(getattr(route, "header", None), "stamp", None)
    sec = int(getattr(stamp, "sec", 0))
    nanosec = int(getattr(stamp, "nanosec", 0))
    return (task, sec, nanosec)


@dataclass(frozen=True)
class ActivePlan:
    """Tracked endpoint and timing of the most recent accepted VLM plan."""

    endpoint_xy: tuple[float, float]
    accepted_at: float
    mission_key: MissionKey


class ReplanGatePolicy:
    """Pure, thread-safe decision policy for when to forward a ``MemoMotionPlan`` request."""

    def __init__(
        self,
        *,
        replan_dist_m: float = 0.4,
        max_speed_mps: float = 0.15,
        max_omega_rps: float = 0.25,
        max_plan_age_s: float = 20.0,
        require_standstill: bool = True,
    ) -> None:
        self.replan_dist_m = replan_dist_m
        self.max_speed_mps = max_speed_mps
        self.max_omega_rps = max_omega_rps
        self.max_plan_age_s = max_plan_age_s
        self.require_standstill = require_standstill

        self._lock = threading.Lock()
        self._autonomy_enabled = False
        self._robot_xy: tuple[float, float] | None = None
        self._robot_speed = 0.0
        self._robot_omega = 0.0
        self._active_plan: ActivePlan | None = None

    def update_autonomy(self, enabled: bool) -> None:
        with self._lock:
            self._autonomy_enabled = bool(enabled)

    def update_odometry(self, x: float, y: float, speed_mps: float, omega_rps: float) -> None:
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        with self._lock:
            self._robot_xy = (float(x), float(y))
            self._robot_speed = float(speed_mps) if math.isfinite(speed_mps) else 0.0
            self._robot_omega = float(omega_rps) if math.isfinite(omega_rps) else 0.0

    def reset(self) -> None:
        with self._lock:
            self._active_plan = None

    def record_plan(
        self,
        endpoint_xy: tuple[float, float],
        mission_key: MissionKey,
        *,
        now: float | None = None,
    ) -> None:
        stamp = time.monotonic() if now is None else now
        with self._lock:
            self._active_plan = ActivePlan(
                endpoint_xy=endpoint_xy,
                accepted_at=stamp,
                mission_key=mission_key,
            )

    def _is_settled_locked(self) -> bool:
        if not self.require_standstill:
            return True
        return self._robot_speed <= self.max_speed_mps and abs(self._robot_omega) <= self.max_omega_rps

    def should_replan(self, mission_key: MissionKey, *, now: float | None = None) -> tuple[bool, str]:
        """Return ``(ready, reason)`` deciding whether to capture a fresh VLM plan now."""
        current = time.monotonic() if now is None else now
        with self._lock:
            plan = self._active_plan
            # New mission, new route revision, or post-reset: allow one initial plan immediately
            # once settled so operators can inspect a plan even before enabling autonomy.
            if plan is None or plan.mission_key != mission_key:
                if not self._is_settled_locked():
                    return False, "waiting for standstill before initial plan"
                return True, "initial mission plan"

            # Never burn repeat VLM queries while autonomy is disabled.
            if not self._autonomy_enabled:
                return False, "autonomy disabled"

            # Hold replanning while Spot is still making progress along the active plan.
            age = current - plan.accepted_at
            expired = self.max_plan_age_s > 0 and age >= self.max_plan_age_s
            if not expired and self._robot_xy is not None:
                remaining = math.hypot(
                    plan.endpoint_xy[0] - self._robot_xy[0],
                    plan.endpoint_xy[1] - self._robot_xy[1],
                )
                if remaining > self.replan_dist_m:
                    return False, f"tracking active plan ({remaining:.2f}m remaining)"

            if not self._is_settled_locked():
                return False, "waiting for standstill at plan endpoint"
            return True, "expired active plan" if expired else "reached end of active plan"


def run_gate(args: argparse.Namespace) -> None:
    """Run the ROS 2 ``MemoMotionPlan`` replan-gating action proxy."""
    import rclpy
    from action_msgs.msg import GoalStatus
    from amrl_msgs.action import MemoMotionPlan
    from nav_msgs.msg import Odometry
    from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import Bool, Empty

    policy = ReplanGatePolicy(
        replan_dist_m=args.replan_dist,
        max_speed_mps=args.max_speed,
        max_omega_rps=args.max_omega,
        max_plan_age_s=args.max_plan_age,
        require_standstill=not args.no_standstill,
    )

    class ReplanGateNode(Node):
        def __init__(self) -> None:
            super().__init__("navagent_replan_gate")
            self._exec_lock = threading.Lock()
            sensor_cb = MutuallyExclusiveCallbackGroup()
            action_cb = ReentrantCallbackGroup()

            self.create_subscription(
                Odometry,
                args.odom_topic,
                self._on_odom,
                qos_profile_sensor_data,
                callback_group=sensor_cb,
            )
            self.create_subscription(
                Bool,
                args.enable_topic,
                self._on_enable,
                10,
                callback_group=sensor_cb,
            )
            self.create_subscription(
                Empty,
                args.reset_topic,
                self._on_reset,
                10,
                callback_group=sensor_cb,
            )

            self._backend = ActionClient(
                self,
                MemoMotionPlan,
                args.backend_action,
                callback_group=action_cb,
            )
            self._server = ActionServer(
                self,
                MemoMotionPlan,
                args.action,
                self._execute,
                goal_callback=self._on_goal,
                cancel_callback=lambda _: CancelResponse.ACCEPT,
                callback_group=action_cb,
            )
            self.get_logger().info(
                f"Replan gate active: {args.action} -> {args.backend_action} "
                f"(replan_dist={args.replan_dist}m, max_plan_age={args.max_plan_age}s)"
            )

        def _on_odom(self, msg: Odometry) -> None:
            pos = msg.pose.pose.position
            twist = msg.twist.twist
            speed = math.hypot(float(twist.linear.x), float(twist.linear.y))
            policy.update_odometry(float(pos.x), float(pos.y), speed, float(twist.angular.z))

        def _on_enable(self, msg: Bool) -> None:
            policy.update_autonomy(bool(msg.data))

        def _on_reset(self, _msg: Empty) -> None:
            policy.reset()

        def _on_goal(self, _goal_request: MemoMotionPlan.Goal) -> GoalResponse:
            return GoalResponse.ACCEPT

        def _execute(self, goal_handle: Any) -> MemoMotionPlan.Result:
            result = MemoMotionPlan.Result()
            if not self._exec_lock.acquire(blocking=False):
                goal_handle.abort()
                return result
            try:
                mission_key = mission_key_from_goal(goal_handle.request)
                while rclpy.ok():
                    if goal_handle.is_cancel_requested:
                        goal_handle.canceled()
                        return result
                    ready, _reason = policy.should_replan(mission_key)
                    if ready:
                        break
                    time.sleep(0.05)

                if not rclpy.ok() or goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                    return result

                if not self._backend.wait_for_server(timeout_sec=5.0):
                    self.get_logger().warn(f"Backend action {args.backend_action} unavailable")
                    goal_handle.abort()
                    return result

                send_future = self._backend.send_goal_async(goal_handle.request)
                while rclpy.ok() and not send_future.done():
                    if goal_handle.is_cancel_requested:
                        goal_handle.canceled()
                        return result
                    time.sleep(0.02)

                backend_handle = send_future.result() if send_future.done() else None
                if backend_handle is None or not backend_handle.accepted:
                    goal_handle.abort()
                    return result

                result_future = backend_handle.get_result_async()
                while rclpy.ok() and not result_future.done():
                    if goal_handle.is_cancel_requested:
                        backend_handle.cancel_goal_async()
                        goal_handle.canceled()
                        return result
                    time.sleep(0.02)

                if not result_future.done():
                    backend_handle.cancel_goal_async()
                    goal_handle.canceled()
                    return result

                wrapped = result_future.result()
                if wrapped.status != GoalStatus.STATUS_SUCCEEDED or wrapped.result is None:
                    if wrapped.status == GoalStatus.STATUS_CANCELED:
                        goal_handle.canceled()
                    else:
                        goal_handle.abort()
                    return result

                reply = wrapped.result
                if reply.plan.poses:
                    endpoint_xy = endpoint_xy_in_odom(reply.image_pose, reply.plan.poses[-1])
                    policy.record_plan(endpoint_xy, mission_key)
                goal_handle.succeed()
                return reply
            finally:
                self._exec_lock.release()

    rclpy.init()
    node = ReplanGateNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", default="/memo/motion_plan", help="public MemoMotionPlan action")
    parser.add_argument(
        "--backend-action",
        default="/memo/motion_plan_backend",
        help="internal motion_planner action",
    )
    parser.add_argument("--odom-topic", default="/odometry")
    parser.add_argument("--enable-topic", default="/autonomy_arbiter/enabled")
    parser.add_argument("--reset-topic", default="/reset_nav_goals")
    parser.add_argument("--replan-dist", type=float, default=0.4, help="endpoint proximity to trigger replan (m)")
    parser.add_argument("--max-speed", type=float, default=0.15, help="standstill linear speed threshold (m/s)")
    parser.add_argument("--max-omega", type=float, default=0.25, help="standstill angular speed threshold (rad/s)")
    parser.add_argument("--max-plan-age", type=float, default=20.0, help="stall/expiry replan age when enabled (s)")
    parser.add_argument("--no-standstill", action="store_true", help="do not wait for standstill before replanning")
    run_gate(parser.parse_args())


if __name__ == "__main__":
    main()
