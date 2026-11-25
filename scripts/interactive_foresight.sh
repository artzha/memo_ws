#!/usr/bin/env bash
# Components used by spot_interactive_mode's optional Foresight panes.
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS"
export ROS_WORKSPACE="$WS"
case "${1:-}" in
  server)
    exec ros2 launch legged_deployment edgellm_server.launch.py repo_dir:="$WS/src/foresight_public"
    ;;
  camera)
    exec ros2 run k4a_ros depth_to_lidar --points=false --depth=true --scan=true --rgb=true --fps=15 --resolution=720
    ;;
  planner)
    echo 'Waiting for Foresight model server on port 8002...'
    python3 - <<'PY'
import time
import urllib.request
while True:
    try:
        with urllib.request.urlopen('http://127.0.0.1:8002/health', timeout=2) as response:
            if response.status == 200:
                break
    except OSError:
        pass
    time.sleep(1)
PY
    exec ros2 launch legged_deployment deployment.launch.py \
      planner_config:="$WS/install/legged_deployment/share/legged_deployment/config/waypoint_planner_edgellm.yaml" \
      webviz_bridge:=false carrot_adapter:=true interactive_bridge:=true
    ;;
  navigation)
    exec ros2 run graph_navigation navigation \
      --robot_config="$WS/src/graph_navigation/config/navigation_interactive_foresight.lua" \
      --interactive_foresight=true --twist_drive_topic=/foresight/cmd_vel
    ;;
  *) echo 'usage: interactive_foresight.sh server|camera|planner|navigation' >&2; exit 2 ;;
esac
