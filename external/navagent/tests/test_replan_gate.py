"""Test the isolated ReplanGatePolicy state machine and odom endpoint projection."""

import math
from types import SimpleNamespace

import pytest

from navagent.replan_gate import (
    ReplanGatePolicy,
    endpoint_xy_in_odom,
    mission_key_from_goal,
)


def _pose(x, y, z=0.0, yaw=0.0):
    return SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=x, y=y, z=z),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0)),
        )
    )


def test_endpoint_xy_in_odom_applies_yaw_and_translation():
    # Robot at (10, 5) facing +90 deg (+Y in odom); local plan endpoint 2 m forward (+X in base_link)
    # should land at (10, 7) in odom.
    image_pose = _pose(10.0, 5.0, yaw=math.pi / 2.0)
    plan_end = _pose(2.0, 0.0)
    ox, oy = endpoint_xy_in_odom(image_pose, plan_end)
    assert ox == pytest.approx(10.0, abs=1e-6)
    assert oy == pytest.approx(7.0, abs=1e-6)


def test_replan_gate_suppresses_idle_and_mid_motion_calls():
    gate = ReplanGatePolicy(replan_dist_m=0.4, max_speed_mps=0.15, max_plan_age_s=20.0)
    mission_a = ("Navigate to cone", 1, 0)
    mission_b = ("Follow sidewalk", 2, 0)

    # 1. Fresh mission while idle & stationary -> allows 1 initial preview plan.
    gate.update_odometry(0.0, 0.0, 0.0, 0.0)
    ready, reason = gate.should_replan(mission_a, now=100.0)
    assert ready and "initial" in reason

    # Record a 2.0 m forward plan; while autonomy is OFF, zero repeat calls fire (even if expired).
    gate.record_plan((2.0, 0.0), mission_a, now=108.0)
    ready, reason = gate.should_replan(mission_a, now=109.0)
    assert not ready and "disabled" in reason
    ready, reason = gate.should_replan(mission_a, now=500.0)
    assert not ready and "disabled" in reason

    # 2. Autonomy enabled while robot is mid-plan (1.2 m left, moving at 0.6 m/s) -> NO mid-motion call!
    gate.update_autonomy(True)
    gate.update_odometry(0.8, 0.0, 0.6, 0.0)
    ready, reason = gate.should_replan(mission_a, now=112.0)
    assert not ready and "tracking" in reason

    # 3. Robot reaches within 0.4 m of endpoint (1.7 m -> 0.3 m left) but is still decelerating -> waits!
    gate.update_odometry(1.7, 0.0, 0.35, 0.0)
    ready, reason = gate.should_replan(mission_a, now=114.0)
    assert not ready and "standstill" in reason

    # 4. Robot settles to standstill near endpoint -> triggers fresh replan!
    gate.update_odometry(1.75, 0.0, 0.05, 0.02)
    ready, reason = gate.should_replan(mission_a, now=114.5)
    assert ready and "reached end" in reason

    # 5. Blocked obstacle: robot stuck at 0.5 m (1.5 m left) for > max_plan_age_s -> expires and replans!
    gate.record_plan((2.0, 0.0), mission_a, now=122.0)
    gate.update_odometry(0.5, 0.0, 0.0, 0.0)
    assert not gate.should_replan(mission_a, now=135.0)[0]
    ready, reason = gate.should_replan(mission_a, now=143.0)
    assert ready and "expired" in reason

    # 6. New task/route triggers immediately even while autonomy is off.
    gate.update_autonomy(False)
    ready, reason = gate.should_replan(mission_b, now=144.0)
    assert ready and "initial" in reason

    # 7. Reset clears active plan so next query starts fresh.
    gate.record_plan((5.0, 0.0), mission_b, now=145.0)
    assert not gate.should_replan(mission_b, now=146.0)[0]
    gate.reset()
    assert gate.should_replan(mission_b, now=146.5)[0]


def test_mission_key_from_goal():
    goal = SimpleNamespace(
        task="  go left  ",
        route=SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=42, nanosec=7))),
    )
    assert mission_key_from_goal(goal) == ("go left", 42, 7)
