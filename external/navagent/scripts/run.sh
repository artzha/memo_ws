#!/usr/bin/env bash
# Unified in-container service runner for every pane of external/navagent/tmux/navagent.yaml.
set -eo pipefail

NAVAGENT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE_DIR="${ROS_WORKSPACE:-$(cd -- "$NAVAGENT_DIR/../.." && pwd)}"
cd "$WORKSPACE_DIR"
export ROS_WORKSPACE="$WORKSPACE_DIR"

# Layer the base workspace install/ underlay when running inside a git worktree so
# driver packages built only in the primary workspace (e.g., ironback_description,
# spot_velodyne, gps_phone_interface) are available while this worktree's install/
# always takes precedence in AMENT_PREFIX_PATH, LD_LIBRARY_PATH, and PYTHONPATH.
if [[ -n "${MEMO_BASE_WORKSPACE:-}" && -f "$MEMO_BASE_WORKSPACE/install/local_setup.bash" ]]; then
    unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH
    LD_LIBRARY_PATH=$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v "^$WORKSPACE_DIR/install/" | paste -sd: -)
    PYTHONPATH=$(printf '%s' "${PYTHONPATH:-}" | tr ':' '\n' | grep -v "^$WORKSPACE_DIR/install/" | paste -sd: -)
    export LD_LIBRARY_PATH PYTHONPATH
    source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
    for _opt_ws in /opt/cv_bridge_ws /opt/bosdyn_ws /opt/vn_ws; do
        [[ -f "$_opt_ws/install/local_setup.bash" ]] && source "$_opt_ws/install/local_setup.bash"
    done
    source "$MEMO_BASE_WORKSPACE/install/local_setup.bash"
fi
if [[ -f "$WORKSPACE_DIR/install/local_setup.bash" ]]; then
    source "$WORKSPACE_DIR/install/local_setup.bash"
fi

VENV_DIR="$WORKSPACE_DIR/build/navagent/venv"
TIMEOUT_S="${NAVAGENT_TIMEOUT_S:-60}"
CALIBRATION_DIR="${NAVAGENT_CALIBRATION_DIR:-$WORKSPACE_DIR/data/calibration/results/mission_20261107}"
if [[ "$CALIBRATION_DIR" != /* ]]; then
    CALIBRATION_DIR="$WORKSPACE_DIR/$CALIBRATION_DIR"
fi
VELODYNE_IP="${NAVAGENT_VELODYNE_IP:-192.168.50.201}"

resolve_provider() {
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        echo "Run external/navagent/scripts/setup.sh in the deployment container first." >&2
        exit 1
    fi
    "$VENV_DIR/bin/python" -c 'from navagent.settings import resolve_model; print(resolve_model()[0])'
}

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <spot|transforms|lidar|camera|gps|imu|joystick|recorder|policy|adapter|controller|bridge|dashboard|kiosk>" >&2
    exit 2
fi

case "$1" in
    # --- Drivers ---
    spot)
        exec ros2 launch spot_driver spot_driver.launch.py \
            config_file:="$WORKSPACE_DIR/params/spot_driver.yaml"
        ;;
    transforms)
        exec ros2 launch ironback_description description.launch.py \
            calibration_dir:="$CALIBRATION_DIR"
        ;;
    lidar)
        exec ros2 launch spot_velodyne velodyne.launch.py \
            device_ip:="$VELODYNE_IP"
        ;;
    camera)
        exec ros2 run k4a_ros depth_to_lidar --points=false --depth=true
        ;;
    gps)
        exec ros2 launch gps_phone_interface launch.py
        ;;
    imu)
        exec ros2 launch "$WORKSPACE_DIR/config/vectornav.launch.py"
        ;;
    joystick)
        exec ros2 run joystick joystick_node \
            --config="$WORKSPACE_DIR/src/joystick/joystick/config/joystick.lua"
        ;;
    recorder)
        exec ros2 launch av_recorder recorder.launch.py
        ;;

    # --- NavAgent planner + stock async controller ---
    policy)
        provider=$(resolve_provider)
        if [[ "$provider" == memo ]]; then
            exec ros2 launch memo_deployment edgellm_server.launch.py
        fi
        policy_args=(--timeout "$TIMEOUT_S")
        if [[ -n "${NAVAGENT_CACHE_DIR:-}" ]]; then
            policy_args+=(--cache-dir "$NAVAGENT_CACHE_DIR")
        fi
        if [[ -n "${NAVAGENT_TRAJECTORY_LOG:-}" ]]; then
            policy_args+=(--trajectory-log "$NAVAGENT_TRAJECTORY_LOG")
        fi
        if [[ -n "${NAVAGENT_REASONING_EFFORT:-}" ]]; then
            policy_args+=(--reasoning-effort "$NAVAGENT_REASONING_EFFORT")
        fi
        exec "$VENV_DIR/bin/navagent-policy" "${policy_args[@]}"
        ;;
    adapter)
        provider=$(resolve_provider)
        backend_port=8003
        if [[ "$provider" == memo ]]; then
            backend_port=8001
        fi
        adapter_timeout=$("$VENV_DIR/bin/python" -c "print(float('$TIMEOUT_S') + 2.0)")
        exec ros2 launch "$NAVAGENT_DIR/launch/motion_planner.launch.py" \
            namespace:=/memo \
            backend_port:="$backend_port" \
            backend_timeout_s:="$adapter_timeout"
        ;;
    controller)
        exec ros2 run graph_navigation navigation \
            --robot_config="$NAVAGENT_DIR/config/navigation.lua"
        ;;

    # --- Dashboard & operator UI ---
    bridge)
        exec ros2 run webviz websocket \
            --config_file="$NAVAGENT_DIR/config/webviz.lua"
        ;;
    dashboard)
        if [[ ! -x "$VENV_DIR/bin/navagent-dashboard" ]]; then
            echo "Run external/navagent/scripts/setup.sh in the deployment container first." >&2
            exit 1
        fi
        exec "$VENV_DIR/bin/navagent-dashboard" \
            --page-root "$WORKSPACE_DIR/src/webviz" \
            --overlay-root "$NAVAGENT_DIR/web"
        ;;
    kiosk)
        exec "$WORKSPACE_DIR/scripts/open_dashboard.sh" --tab robot
        ;;

    *)
        echo "Unknown service: $1" >&2
        echo "Expected: spot, transforms, lidar, camera, gps, imu, joystick, recorder, policy, adapter, controller, bridge, dashboard, or kiosk." >&2
        exit 2
        ;;
esac
