"""Test ROS 2 ForesightPlannerMsg correlation and JSONL replay construction."""

import base64
import io
import json

import numpy as np
from PIL import Image
import pytest

from navagent.vlm_plan_node import (
    PlanCorrelator,
    build_foresight_msg,
    float_stamp_to_ms,
    record_to_foresight_msg,
    stamp_to_ms,
)


def test_plan_correlator_matches_by_millisecond_stamp_and_grace_timeout():
    correlator = PlanCorrelator(image_grace_s=0.5, max_age_s=10.0)
    t_ms = stamp_to_ms(1_796_000_123, 456_789_000)
    # Float seconds conversion in motion_planner_node can drift by ~100ns; ms key matches cleanly.
    assert float_stamp_to_ms(1_796_000_123 + 456_789_000 * 1e-9) == t_ms

    correlator.add_path(t_ms, "path-1", now=100.0)
    correlator.add_status(t_ms, {"thinking_text": "clear ahead"}, now=100.05)
    assert correlator.pop_ready(now=100.1) == []

    correlator.add_image(t_ms, "img-1", now=100.15)
    ready = correlator.pop_ready(now=100.16)
    assert len(ready) == 1
    assert (ready[0].path, ready[0].image) == ("path-1", "img-1")

    # Missing optional image still flushes after image_grace_s.
    t2_ms = t_ms + 500
    correlator.add_path(t2_ms, "path-2", now=101.0)
    correlator.add_status(t2_ms, {"thinking_text": "turn left"}, now=101.05)
    assert correlator.pop_ready(now=101.3) == []
    ready2 = correlator.pop_ready(now=101.6)
    assert len(ready2) == 1 and ready2[0].image is None


def test_build_and_replay_foresight_planner_msg():
    pytest.importorskip("amrl_msgs.msg")
    from nav_msgs.msg import Path as RosPath
    from sensor_msgs.msg import CompressedImage

    path = RosPath()
    path.header.frame_id = "base_link"
    path.header.stamp.sec = 100
    path.header.stamp.nanosec = 250_000_000

    image = CompressedImage()
    image.header = path.header
    image.format = "jpeg"
    image.data = [1, 2, 3, 4]

    status = {
        "provider": "gemini",
        "model": "gemini-4-hydrogen",
        "inference_ms": 420.5,
        "model_turns": 1,
        "cache_hit": False,
        "query_hash": "a" * 64,
        "thinking_text": "Follow walkway on the right.",
        "motion_text": "step: 16 poses (final x=1.60m, y=0.00m, z=0.00m, yaw=0.00rad)",
        "task": "Stay on the walkway",
    }
    msg = build_foresight_msg(path=path, status=status, reflection_id=7, image=image)
    assert msg.header.frame_id == "base_link"
    assert msg.reflection_id == 7
    assert msg.verdict.data is True
    assert msg.thinking_text.data == "Follow walkway on the right."
    assert msg.motion_text.data.startswith("step: 16 poses")
    assert list(msg.motion_image.data) == [1, 2, 3, 4]
    reason = json.loads(msg.reason.data)
    assert reason["provider"] == "gemini" and reason["query_hash"] == "a" * 64
    if hasattr(msg, "goal_command"):
        assert msg.goal_command.data == "Stay on the walkway"

    # Reconstruct directly from a saved JSONL trajectory record.
    buf = io.BytesIO()
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    record = {
        "unix_time": 1700000000.5,
        "status": "ok",
        "provider": "openai",
        "model": "gpt-6.2-sol",
        "task": "Cross plaza",
        "thinking_text": "Open plaza ahead.",
        "motion_text": "step: 16 poses",
        "waypoints": [[0.2 * i, 0.0, 0.0, 0.0] for i in range(1, 17)],
        "agent_trajectory": {
            "initial_input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "{}"},
                        {"type": "input_image", "image_url": f"data:image/png;base64,{png_b64}"},
                    ],
                }
            ]
        },
    }
    replayed = record_to_foresight_msg(record, reflection_id=3)
    assert replayed.reflection_id == 3
    assert replayed.verdict.data is True
    assert len(replayed.path.poses) == 16
    assert replayed.path.poses[-1].pose.position.x == pytest.approx(3.2)
    assert replayed.thinking_text.data == "Open plaza ahead."
    assert replayed.motion_image.format == "png"
    assert bytes(replayed.motion_image.data) == buf.getvalue()
