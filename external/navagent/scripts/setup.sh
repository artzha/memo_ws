#!/usr/bin/env bash
# Set up the self-contained NavAgent Python environment inside the deployment container.
# Stock MEMO ROS packages (amrl_msgs, graph_navigation, webviz, memo_deployment) are
# reused directly; no separate C++ overlay build is required.
set -euo pipefail

NAVAGENT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE_DIR="${ROS_WORKSPACE:-$(cd -- "$NAVAGENT_DIR/../.." && pwd)}"

cd "$WORKSPACE_DIR"
if [[ ! -r "$WORKSPACE_DIR/install/setup.bash" ]]; then
    echo "Build the base MEMO workspace in this deployment container before setting up NavAgent." >&2
    exit 1
fi

VENV_DIR="$WORKSPACE_DIR/build/navagent/venv"
mkdir -p "$WORKSPACE_DIR/build/navagent"
install -d -m 700 "$WORKSPACE_DIR/data/navagent"
mkdir -p "$WORKSPACE_DIR/data/navagent/trajectories"

exec 9>"$WORKSPACE_DIR/build/navagent/setup.lock"
flock -n 9 || {
    echo "Another NavAgent setup is already running in this workspace." >&2
    exit 1
}

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    python3 -m venv --system-site-packages "$VENV_DIR"
fi

# Install editable against the venv (uses offline wheel cache / system packages if offline).
if ! "$VENV_DIR/bin/python" -m pip install --no-build-isolation --no-deps -e "$NAVAGENT_DIR" >/dev/null 2>&1; then
    "$VENV_DIR/bin/python" -m pip install -e "$NAVAGENT_DIR"
elif ! "$VENV_DIR/bin/python" -c 'import httpx, mcp, numpy, PIL' >/dev/null 2>&1; then
    "$VENV_DIR/bin/python" -m pip install -e "$NAVAGENT_DIR"
fi

echo "NavAgent environment ready at $VENV_DIR."
echo "Launch the full stack from the host with:"
echo "  tmuxinator start -p external/navagent/tmux/navagent.yaml"
