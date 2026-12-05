#!/usr/bin/env bash
# Set up the self-contained NavAgent Python environment.
#
# Default (robot / ROS deployment container):
#   Reuses stock MEMO ROS packages (amrl_msgs, graph_navigation, webviz, memo_deployment);
#   no separate C++ overlay build is required.
#
# --sim (host / GPU simulation node without ROS 2):
#   Skips the colcon install/setup.bash check and builds a standalone venv for running
#   navagent-policy alongside Isaac Sim (memo_sim).
set -euo pipefail

SIM_MODE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --sim)
            SIM_MODE=1
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--sim]" >&2
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            echo "Usage: $0 [--sim]" >&2
            exit 2
            ;;
    esac
done

NAVAGENT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE_DIR="${ROS_WORKSPACE:-$(cd -- "$NAVAGENT_DIR/../.." && pwd)}"

cd "$WORKSPACE_DIR"
if [[ "$SIM_MODE" -eq 0 && ! -r "$WORKSPACE_DIR/install/setup.bash" ]]; then
    echo "Build the base MEMO workspace in this deployment container before setting up NavAgent." >&2
    echo "For non-ROS simulation hosts, run: $0 --sim" >&2
    exit 1
fi

VENV_DIR="${NAVAGENT_VENV_DIR:-$WORKSPACE_DIR/build/navagent/venv}"
mkdir -p "$(dirname -- "$VENV_DIR")" "$WORKSPACE_DIR/build/navagent"
install -d -m 700 "$WORKSPACE_DIR/data/navagent"
mkdir -p "$WORKSPACE_DIR/data/navagent/trajectories"

if command -v flock >/dev/null 2>&1; then
    exec 9>"$WORKSPACE_DIR/build/navagent/setup.lock"
    flock -n 9 || {
        echo "Another NavAgent setup is already running in this workspace." >&2
        exit 1
    }
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    if [[ "$SIM_MODE" -eq 1 ]]; then
        python3 -m venv "$VENV_DIR"
    else
        python3 -m venv --system-site-packages "$VENV_DIR"
    fi
fi

# Install editable against the venv (uses offline wheel cache / system packages if offline).
if [[ "$SIM_MODE" -eq 1 ]] && command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_DIR/bin/python" -e "$NAVAGENT_DIR"
elif ! "$VENV_DIR/bin/python" -m pip install --no-build-isolation --no-deps -e "$NAVAGENT_DIR" >/dev/null 2>&1; then
    "$VENV_DIR/bin/python" -m pip install -e "$NAVAGENT_DIR"
elif ! "$VENV_DIR/bin/python" -c 'import httpx, mcp, numpy, PIL' >/dev/null 2>&1; then
    "$VENV_DIR/bin/python" -m pip install -e "$NAVAGENT_DIR"
fi

echo "NavAgent environment ready at $VENV_DIR."
if [[ "$SIM_MODE" -eq 1 ]]; then
    echo "Start the host policy server for Isaac Sim with:"
    echo "  external/navagent/scripts/serve_sim.sh"
else
    echo "Launch the full stack from the host with:"
    echo "  tmuxinator start -p external/navagent/tmux/navagent.yaml"
fi
