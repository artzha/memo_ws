#!/usr/bin/env bash
# Host-side pane entrypoint invoked by external/navagent/tmux/navagent.yaml.
# Forwards only the scoped NavAgent environment variables needed by each service
# into the unified workspace container using ./container cmd -e ...
set -euo pipefail

NAVAGENT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE_DIR=$(cd -- "$NAVAGENT_DIR/../.." && pwd)

with_selection=false
with_key=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-selection) with_selection=true; shift ;;
        --with-key) with_selection=true; with_key=true; shift ;;
        -h|--help)
            echo "Usage: $0 [--with-selection|--with-key] <service>"
            exit 0
            ;;
        *) break ;;
    esac
done

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 [--with-selection|--with-key] <service>" >&2
    exit 2
fi
service="$1"

env_flags=()
if $with_selection; then
    env_flags+=(
        -e NAVAGENT_PROVIDER
        -e NAVAGENT_MODEL
        -e NAVAGENT_REASONING_EFFORT
        -e NAVAGENT_TIMEOUT_S
        -e NAVAGENT_CACHE_DIR
        -e NAVAGENT_TRAJECTORY_LOG
    )
fi

if $with_key; then
    provider=$(PYTHONPATH="$NAVAGENT_DIR" python3 -c 'from navagent.settings import resolve_model; print(resolve_model()[0])')
    case "$provider" in
        openai) env_flags+=(-e OPENAI_API_KEY) ;;
        anthropic) env_flags+=(-e ANTHROPIC_API_KEY) ;;
        gemini) env_flags+=(-e GEMINI_API_KEY -e GOOGLE_API_KEY) ;;
    esac
fi

for optional_var in NAVAGENT_CALIBRATION_DIR NAVAGENT_VELODYNE_IP NAVAGENT_TIMEOUT_S; do
    if [[ -n "${!optional_var:-}" ]]; then
        env_flags+=(-e "$optional_var")
    fi
done

CONTAINER_NAME="${NAVAGENT_CONTAINER_NAME:-navagent}"
IMAGE_NAME="${NAVAGENT_IMAGE_NAME:-$(<"$WORKSPACE_DIR/config/name")}"

exec "$WORKSPACE_DIR/container" cmd --name "$CONTAINER_NAME" --image "$IMAGE_NAME" "${env_flags[@]}" "external/navagent/scripts/run.sh $service"
