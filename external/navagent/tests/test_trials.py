"""Test model selection helpers, workspace discovery, and MCAP trial scoring."""

import json
from types import SimpleNamespace

import pytest

from navagent import settings, trials
from navagent.settings import (
    MEMO_POLICY_PORT,
    POLICY_PORT,
    resolve_model,
    resolve_selection,
    workspace_root,
)


def test_selection_and_native_checkpoint(monkeypatch):
    monkeypatch.setenv("NAVAGENT_PROVIDER", "openai")
    monkeypatch.setenv("NAVAGENT_MODEL", "pinned-test-id")
    assert resolve_model() == ("openai", "pinned-test-id")
    selection = resolve_selection()
    assert selection.is_hosted and selection.backend_port == POLICY_PORT
    assert resolve_model("anthropic") == ("anthropic", "claude-sonnet-5-5")
    monkeypatch.delenv("NAVAGENT_PROVIDER")
    assert resolve_model("openai") == ("openai", "pinned-test-id")
    with pytest.raises(ValueError):
        resolve_model("memo", "hosted-model")
    with pytest.raises(ValueError):
        resolve_selection("memo")
    monkeypatch.delenv("NAVAGENT_MODEL")
    memo_selection = resolve_selection("memo")
    assert not memo_selection.is_hosted and memo_selection.backend_port == MEMO_POLICY_PORT

    answers = {
        settings.DASHBOARD_PORT: {"provider": "memo", "model": "installed MEMO checkpoint"},
        MEMO_POLICY_PORT: {"checkpoint": "/models/native.pt"},
    }
    monkeypatch.setattr(trials, "local_json", lambda port, path: answers[port])
    native = trials.active_policy(False)
    assert native["model"] == "/models/native.pt"
    assert native["namespace"] == "/memo"
    assert native["cadence"] == "continuous"
    assert trials.active_policy(True)["cadence"] == "continuous"

    answers[settings.DASHBOARD_PORT] = {"provider": "openai", "model": "pinned-test-id"}
    answers[POLICY_PORT] = {"provider": "anthropic", "model": "other-model"}
    with pytest.raises(ValueError, match="disagree"):
        trials.active_policy(False)


def test_workspace_root_prefers_ros_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_WORKSPACE", str(tmp_path))
    assert workspace_root() == tmp_path


def test_score_real_mcap(tmp_path):
    rosbag = pytest.importorskip("rosbag2_py")
    from action_msgs.msg import GoalStatus, GoalStatusArray
    from amrl_msgs.msg import GPSMsg, MissionStatusMsg
    from nav_msgs.msg import Odometry
    from rclpy.serialization import serialize_message
    from std_msgs.msg import String

    (tmp_path / "trial.json").write_text(
        json.dumps({"namespace": "/memo", "provider": "gemini", "model": "fixture"})
    )
    writer = rosbag.SequentialWriter()
    writer.open(
        rosbag.StorageOptions(uri=str(tmp_path / "bag"), storage_id="mcap"),
        rosbag.ConverterOptions("", ""),
    )
    status = "/memo/status"
    action = "/memo/motion_plan/_action/status"
    for idx, (name, msg_type) in enumerate(
        [
            ("/odometry", "nav_msgs/msg/Odometry"),
            (status, "std_msgs/msg/String"),
            (action, "action_msgs/msg/GoalStatusArray"),
            ("/navigation/mission_status", "amrl_msgs/msg/MissionStatusMsg"),
        ]
    ):
        writer.create_topic(
            rosbag.TopicMetadata(id=idx, name=name, type=msg_type, serialization_format="cdr")
        )
    pose = Odometry()
    writer.write("/odometry", serialize_message(pose), 1_000_000_000)
    pose.pose.pose.position.y = 3.0
    pose.pose.pose.position.x = 4.0
    writer.write("/odometry", serialize_message(pose), 2_000_000_000)
    result = String(
        data=json.dumps(
            {
                "provider": "gemini",
                "model": "fixture",
                "inference_ms": 90.0,
                "served_model": "revision-1",
            }
        )
    )
    writer.write(status, serialize_message(result), 3_000_000_000)
    mission = MissionStatusMsg(mission_id=1)
    mission.goals.data = [GPSMsg(), GPSMsg(), GPSMsg()]
    mission.goals_reached.data = [GPSMsg()]
    writer.write("/navigation/mission_status", serialize_message(mission), 3_000_000_100)
    aborted = GoalStatusArray(status_list=[GoalStatus(status=GoalStatus.STATUS_ABORTED)])
    for stamp in (4, 5):
        writer.write(action, serialize_message(aborted), stamp * 10**9)
    del writer  # flush metadata before reopening the bag

    row = trials.summarize(tmp_path)
    assert row["outcome"] == "unscored" and row["interventions"] is None
    assert row["recorded_s"] == 4.0 and row["odom_xy_m"] == 5.0
    assert row["actions_aborted"] == row["plans_published"] == 1
    assert row["route_waypoints_reached"] == 1 and row["route_waypoints_total"] == 3
    assert row["served_models"] == "revision-1" and row["median_inference_ms"] == 90.0
    trials.label(SimpleNamespace(trial=tmp_path, outcome="incomplete", interventions=2))
    assert trials.summarize(tmp_path)["interventions"] == 2
