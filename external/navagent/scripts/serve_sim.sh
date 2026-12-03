#!/usr/bin/env bash
# Standalone host launcher for navagent-sim-policy when running closed-loop evaluations in memo_sim
# (Isaac Sim / Isaac Lab 3.0). Keeps API keys on the host outside the --cleanenv sim container;
# the sim container reaches this loopback server via --network host on 127.0.0.1:8003.
set -euo pipefail

NAVAGENT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE_DIR="${ROS_WORKSPACE:-$(cd -- "$NAVAGENT_DIR/../.." && pwd)}"
VENV_DIR="${NAVAGENT_VENV_DIR:-$WORKSPACE_DIR/build/navagent/venv}"
MEMO_REPO_DIR="${MEMO_REPO_DIR:-$WORKSPACE_DIR/src/memo}"

if [[ ! -x "$VENV_DIR/bin/navagent-sim-policy" ]]; then
    echo "NavAgent sim venv not found at $VENV_DIR." >&2
    echo "Run: external/navagent/scripts/setup.sh --sim" >&2
    exit 1
fi

export ROS_WORKSPACE="$WORKSPACE_DIR"

PORT="${NAVAGENT_PORT:-8003}"
TIMEOUT_S="${NAVAGENT_TIMEOUT_S:-60}"
POLICY_ARGS=(--port "$PORT" --timeout "$TIMEOUT_S")

if [[ -n "${NAVAGENT_CACHE_DIR:-}" ]]; then
    POLICY_ARGS+=(--cache-dir "$NAVAGENT_CACHE_DIR")
fi
if [[ -n "${NAVAGENT_TRAJECTORY_LOG:-}" ]]; then
    POLICY_ARGS+=(--trajectory-log "$NAVAGENT_TRAJECTORY_LOG")
fi
if [[ -n "${NAVAGENT_REASONING_EFFORT:-}" ]]; then
    POLICY_ARGS+=(--reasoning-effort "$NAVAGENT_REASONING_EFFORT")
fi

echo "[navagent] Starting standalone sim policy server on http://127.0.0.1:${PORT} (timeout=${TIMEOUT_S}s)"
echo "[navagent] Launch Isaac Sim closed-loop eval in another terminal:"
echo "  cd $MEMO_REPO_DIR && ./container cmd 'python scripts/sim/run.py --config-name sbgs_runner policy=navagent policy.port=${PORT}'"

exec "$VENV_DIR/bin/navagent-sim-policy" "${POLICY_ARGS[@]}" "$@"
