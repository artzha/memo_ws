#!/usr/bin/env bash
# A profile pane, inside the deployed Spot container.
set -eo pipefail
workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$workspace"
export ROS_WORKSPACE="$workspace"
overlay="$workspace/build/navagent"
if [[ ! -f "$overlay/install/local_setup.bash" ]]; then
    echo "Run scripts/setup_navagent.sh in the deployment container first." >&2
    exit 1
fi
source "$overlay/install/local_setup.bash"
if [[ "$1" == policy || "$1" == adapter ]]; then
    provider=$("$overlay/venv/bin/python" -c 'from navagent.settings import resolve_model; print(resolve_model()[0])')
fi
case "$1" in
    policy)
        if [[ "$provider" == memo ]]; then
            exec ros2 launch memo_deployment edgellm_server.launch.py
        fi
        exec "$overlay/venv/bin/navagent-policy" --timeout 60 ;;
    adapter)
        backend_port=8003
        if [[ "$provider" == memo ]]; then backend_port=8001; fi
        exec ros2 launch "$workspace/navagent/launch/motion_planner.launch.py" backend_port:="$backend_port" ;;
    controller) exec ros2 run graph_navigation navigation --robot_config="$workspace/navagent/config/navigation.lua" ;;
    bridge) exec ros2 run webviz websocket --config_file="$workspace/navagent/config/webviz.lua" ;;
    dashboard) exec "$overlay/venv/bin/python" -m navagent.dashboard --page-root "$overlay/src/webviz" ;;
    *) echo "Expected policy, adapter, controller, bridge, or dashboard." >&2; exit 2 ;;
esac
