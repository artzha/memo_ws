#!/usr/bin/env bash
# Launch the NavAgent overlay and the existing Spot drivers from their separate workspaces.
set -euo pipefail

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
robot_workspace=/home/ros/memo_ws
robot_container=memo_ws
agent_container=navagent-gemini-live
mux=(tmux -L navagent)

if "${mux[@]}" has-session -t '=navagent' 2>/dev/null; then
    echo 'NavAgent session already exists. Inspect it with tmux -L navagent attach -t navagent.'
    exit 0
fi

if [[ ! -x "$workspace/build/navagent/venv/bin/navagent-policy" ||
      ! -f "$workspace/build/navagent/install/local_setup.bash" ||
      ! -f "$robot_workspace/data/osrm/texas_foot_mld/texas-latest.osrm.partition" ||
      ! -d "$robot_workspace/data/calibration/results/mission_20261107" ]]; then
    echo 'The NavAgent overlay, Spot calibration, or pedestrian map is missing.' >&2
    exit 1
fi

container_running() {
    [[ $(docker container inspect -f '{{.State.Running}}' "$1" 2>/dev/null) == true ]]
}

check_idle_container() {
    local name=$1 path=$2 processes
    if [[ $(docker container inspect -f '{{.HostConfig.NetworkMode}} {{.Config.WorkingDir}}' "$name") != "host $path" ]]; then
        echo "$name has a different workspace or network configuration." >&2
        exit 1
    fi
    processes=$(docker top "$name" -eo pid,comm)
    if printf '%s\n' "$processes" |
        rg -q '^\s*\d+\s+(navigation|joystick_node|spot_ros2|navagent-policy|motion_planner|websocket)\s*$'; then
        echo "$name already has a robot or NavAgent process running. Stop that deployment before starting a new session." >&2
        exit 1
    fi
}

if ! container_running "$robot_container"; then
    if docker container inspect "$robot_container" >/dev/null 2>&1; then
        docker start "$robot_container"
    else
        "$robot_workspace/container" start
    fi
fi
check_idle_container "$robot_container" "$robot_workspace"

if ! container_running "$agent_container"; then
    install -d -m 700 "$workspace/data/navagent"
    shared_data=(osrm tiles calibration geolocalizer/labeling/tiles)
    mounts=(-v "$workspace:$workspace:ro" -v "$workspace/data/navagent:$workspace/data/navagent")
    for path in "${shared_data[@]}"; do
        mkdir -p "$workspace/data/$path"
        mounts+=(-v "$robot_workspace/data/$path:$workspace/data/$path:ro")
    done
    docker run -d --rm --init --name "$agent_container" --network host --shm-size 512m \
        --user "$(id -u):$(id -g)" --workdir "$workspace" "${mounts[@]}" \
        -e ROS_WORKSPACE="$workspace" -e PYTHONPATH="$workspace/src/memo" \
        -e NAVAGENT_PROVIDER=gemini -e NAVAGENT_MODEL=gemini-4-hydrogen \
        -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e ROS_DOMAIN_ID=0 \
        memo_ws:latest sleep infinity >/dev/null
fi
check_idle_container "$agent_container" "$workspace"

# Keep the service commands in their original containers and share the host ROS network.
agent_exec=(docker exec -it -e NAVAGENT_PROVIDER=gemini -e NAVAGENT_MODEL=gemini-4-hydrogen "$agent_container")
driver_exec=(docker exec -it "$robot_container")
setup='source /etc/profile.d/ros2.sh && exec '

"${mux[@]}" new-session -d -s navagent -n policy "${agent_exec[@]}" bash -c "${setup}navagent/run.sh policy"
window() {
    local name=$1 command=$2
    shift 2
    "${mux[@]}" new-window -d -t navagent: -n "$name" "$@" bash -c "$setup$command"
}
window adapter 'navagent/run.sh adapter' "${agent_exec[@]}"
window bridge 'navagent/run.sh bridge' "${agent_exec[@]}"
window dashboard 'build/navagent/venv/bin/python -m navagent.dashboard --bind 127.0.0.1 --page-root build/navagent/src/webviz' "${agent_exec[@]}"
window spot 'ros2 launch spot_driver spot_driver.launch.py config_file:="$ROS_WORKSPACE/params/spot_driver.yaml"' "${driver_exec[@]}"
window transforms 'ros2 launch ironback_description description.launch.py calibration_dir:="$ROS_WORKSPACE/data/calibration/results/mission_20261107"' "${driver_exec[@]}"
window lidar 'ros2 launch spot_velodyne velodyne.launch.py device_ip:=192.168.50.201' "${driver_exec[@]}"
window camera 'ros2 run k4a_ros depth_to_lidar --points=false --depth=true' "${driver_exec[@]}"
window gps 'ros2 launch gps_phone_interface launch.py' "${driver_exec[@]}"
window imu 'ros2 launch "$ROS_WORKSPACE/config/vectornav.launch.py"' "${driver_exec[@]}"
window joystick 'ros2 run joystick joystick_node --config="$ROS_WORKSPACE/src/joystick/joystick/config/joystick.lua"' "${driver_exec[@]}"
window controller 'navagent/run.sh controller' "${agent_exec[@]}"
echo 'Started the NavAgent Gemini stack. Inspect it with tmux -L navagent attach -t navagent.'
