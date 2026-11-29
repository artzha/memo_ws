#!/usr/bin/env bash
# Called on the host before tmux starts any robot processes.
set -eu
workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
for session in memo_deployment foresight_nav; do
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "The $session deployment is running. Stop it before selecting NavAgent." >&2
        exit 1
    fi
done
overlay="$workspace/build/navagent"
if [[ ! -f "$overlay/install/local_setup.bash" || ! -x "$overlay/venv/bin/navagent-policy" ]]; then
    echo "Build the NavAgent overlay in this workspace with scripts/setup_navagent.sh." >&2
    exit 1
fi
# Validate the comparison arm before starting drivers or a controller.
PYTHONPATH="$workspace" python3 -c 'from navagent.settings import resolve_model; resolve_model()'
container_name=$(cat "$workspace/config/name")
if docker inspect --type container "$container_name" >/dev/null 2>&1; then
    mounts=$(docker inspect --format '{{range .Mounts}}{{println .Source}}{{end}}' "$container_name")
    if ! grep -Fxq "$workspace" <<< "$mounts"; then
        echo "Container $container_name is mounted to a different workspace than $workspace." >&2
        exit 1
    fi
    # Closing a tmux session can leave docker-exec processes alive.
    if [[ $(docker inspect --format '{{.State.Running}}' "$container_name") == true ]]; then
        processes=$(docker top "$container_name" -eo comm)
        if grep -Eq '^[[:space:]]*(navigation|joystick_node)[[:space:]]*$' <<< "$processes"; then
            echo "A navigation controller or joystick arbiter is still running in $container_name. Stop the active deployment first." >&2
            exit 1
        fi
    fi
fi
# A dedicated tmux server can outlive its previous session. On new-session,
# tmux imports the caller's current values and unsets names absent from it.
# Pass names only, including when an environment key is used instead of a file.
tmux -L navagent start-server \; set-option -ga update-environment \
    'NAVAGENT_PROVIDER NAVAGENT_MODEL OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY GOOGLE_API_KEY'
