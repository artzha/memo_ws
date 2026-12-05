#!/usr/bin/env bash
# Host-side preflight invoked by tmuxinator (on_project_first_start) before panes spawn.
# Validates configuration, checks for conflicting robot deployments, starts the single
# unified workspace container, and verifies required map/calibration data.
set -euo pipefail

NAVAGENT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE_DIR=$(cd -- "$NAVAGENT_DIR/../.." && pwd)

if [[ -n "${IN_CONTAINER_NAME:-}" || -f /.dockerenv ]]; then
    echo "Run tmuxinator and preflight on the host, outside the container." >&2
    exit 1
fi

for tool in docker tmux python3; do
    command -v "$tool" >/dev/null || {
        echo "Required host tool not found: $tool" >&2
        exit 1
    }
done

for session in memo_deployment foresight_nav foresight_demo; do
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "The $session deployment is running. Stop it before starting NavAgent." >&2
        exit 1
    fi
done

VENV_DIR="$WORKSPACE_DIR/build/navagent/venv"
if [[ ! -x "$VENV_DIR/bin/navagent-policy" ]]; then
    echo "NavAgent environment missing. Run: ./container cmd 'external/navagent/scripts/setup.sh'" >&2
    exit 1
fi

# Validate NAVAGENT_PROVIDER / NAVAGENT_MODEL before starting any robot processes.
PYTHONPATH="$NAVAGENT_DIR" python3 -c 'from navagent.settings import resolve_model; resolve_model()'

CONFIG_NAME=$(<"$WORKSPACE_DIR/config/name")
CONTAINER_NAME="${NAVAGENT_CONTAINER_NAME:-navagent}"
IMAGE_NAME="${NAVAGENT_IMAGE_NAME:-$CONFIG_NAME}"
WORKTREE_CONTAINER=$("$WORKSPACE_DIR/container" name)

# Collect unique candidate containers that could hold an active robot deployment.
declare -A seen=()
check_containers=()
for candidate in "$CONTAINER_NAME" "$CONFIG_NAME" "$WORKTREE_CONTAINER" navagent-gemini-live; do
    if [[ -n "$candidate" && -z "${seen[$candidate]:-}" ]]; then
        seen[$candidate]=1
        check_containers+=("$candidate")
    fi
done

for candidate in "${check_containers[@]}"; do
    if [[ "$(docker container inspect -f '{{.State.Running}}' "$candidate" 2>/dev/null || true)" == "true" ]]; then
        processes=$(docker top "$candidate" -eo comm 2>/dev/null || true)
        if grep -Eq '^[[:space:]]*(navigation|joystick_node|spot_ros2|navagent-policy|motion_planner|websocket)[[:space:]]*$' <<< "$processes"; then
            echo "Active robot/NavAgent processes are running in container $candidate." >&2
            echo "Stop the active deployment first with: external/navagent/scripts/stop.sh" >&2
            exit 1
        fi
    fi
done

# If our target container already exists and is running, verify it mounts this workspace.
if [[ "$(docker container inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)" == "true" ]]; then
    mounts=$(docker container inspect --format '{{range .Mounts}}{{println .Source}}{{end}}' "$CONTAINER_NAME")
    if ! grep -Fxq "$WORKSPACE_DIR" <<< "$mounts"; then
        echo "Container $CONTAINER_NAME is mounted to a different workspace than $WORKSPACE_DIR." >&2
        echo "Stop it first with: external/navagent/scripts/stop.sh" >&2
        exit 1
    fi
fi

# Ensure private NavAgent data directory exists with owner-only permissions.
install -d -m 700 "$WORKSPACE_DIR/data/navagent"
mkdir -p "$WORKSPACE_DIR/data/navagent/trajectories"

# Start the single unified container once here to eliminate parallel docker-run races
# when tmuxinator opens all panes simultaneously.
"$WORKSPACE_DIR/container" start --name "$CONTAINER_NAME" --image "$IMAGE_NAME" >/dev/null

# Verify required pedestrian routing and calibration files inside the running container.
CALIBRATION_REL="${NAVAGENT_CALIBRATION_DIR:-data/calibration/results/mission_20261107}"
"$WORKSPACE_DIR/container" cmd --name "$CONTAINER_NAME" --image "$IMAGE_NAME" \
    "test -f \"\$ROS_WORKSPACE/data/osrm/texas_foot_mld/texas-latest.osrm.partition\" && test -d \"\$ROS_WORKSPACE/$CALIBRATION_REL\"" \
    || {
        echo "Missing OSRM map data or calibration directory ($CALIBRATION_REL) inside container $CONTAINER_NAME." >&2
        exit 1
    }

# Ensure the dedicated navagent tmux server propagates selection and credential env vars
# into newly created sessions/panes without leaking literal values into tmux config.
tmux -L navagent start-server \; set-option -ga update-environment \
    'NAVAGENT_CONTAINER_NAME NAVAGENT_IMAGE_NAME NAVAGENT_PROVIDER NAVAGENT_MODEL NAVAGENT_TIMEOUT_S NAVAGENT_CACHE_DIR NAVAGENT_TRAJECTORY_LOG NAVAGENT_CALIBRATION_DIR NAVAGENT_VELODYNE_IP NAVAGENT_KIOSK NAVAGENT_RECORD OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY GOOGLE_API_KEY'
