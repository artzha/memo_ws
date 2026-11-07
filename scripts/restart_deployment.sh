#!/usr/bin/env bash
# Run on the host, outside memo_deployment. Recreate the workspace container so
# orphaned docker-exec processes cannot survive a deployment restart.
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION=memo_deployment
ATTACH=true
STOP_ONLY=false

usage() {
    echo "Usage: $0 [--no-attach] [--stop-only]"
    echo "Stops the deployment session and all jobs in the workspace container."
    echo "Default: recreate the container and start deployment; --no-attach leaves tmux detached."
    echo "--stop-only cleans up without restarting. Workspace files are preserved."
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --no-attach) ATTACH=false ;;
        --stop-only) STOP_ONLY=true ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

if [ -n "${IN_CONTAINER_NAME:-}" ]; then
    echo "Run this script on the host, outside the container it will stop." >&2
    exit 1
fi
for tool in docker tmux flock; do
    command -v "$tool" >/dev/null || { echo "$tool is required" >&2; exit 1; }
done
if ! $STOP_ONLY; then
    command -v tmuxinator >/dev/null || { echo "tmuxinator is required" >&2; exit 1; }
fi
if [ -n "${TMUX:-}" ] && [ "$(tmux display-message -p '#S')" = "$SESSION" ]; then
    echo "Run from a host terminal outside $SESSION; this script closes that session." >&2
    exit 1
fi
NAME="$(<"$WS/config/name")"
[ -n "$NAME" ] || { echo "config/name is empty" >&2; exit 1; }
docker info >/dev/null
if ! $STOP_ONLY; then
    # Check before stopping anything: the container wrapper starts this image.
    docker image inspect "$NAME" >/dev/null
fi

# Serialize cleanup/startup; release before attaching to the session.
mkdir -p "$WS/data"
exec 9>"$WS/data/.deployment-restart.lock"
flock -n 9 || { echo "A deployment restart is already in progress." >&2; exit 1; }
cd "$WS"
if tmux has-session -t "=$SESSION" 2>/dev/null; then
    echo "Closing tmux session $SESSION ..."
    tmux kill-session -t "=$SESSION"
fi

if [ "$(docker container ls -q --filter "name=^/${NAME}$")" ]; then
    echo "Interrupting processes in container $NAME ..."
    INIT_PID="$(docker inspect --format '{{.State.Pid}}' "$NAME")"
    # Docker's process list is container-scoped even with --pid=host. Do not
    # use pkill here: its process search would include unrelated host jobs.
    while read -r pid command; do
        [[ "$pid" =~ ^[0-9]+$ ]] || continue
        [ "$pid" != "$INIT_PID" ] || continue
        case "$command" in bash|sh|sleep|tini|docker-init) continue ;; esac
        kill -INT "$pid" 2>/dev/null || true
    done < <(docker top "$NAME" -eo pid,comm)
    sleep 3  # let launch files, recorders and drivers close cleanly
fi

if $STOP_ONLY; then
    CONTAINER_ID="$(docker container ls -aq --filter "name=^/${NAME}$")"
    if [ -n "$CONTAINER_ID" ]; then
        docker stop --timeout 20 "$CONTAINER_ID"
        # --rm containers disappear on stop; also handle a non-auto-remove one.
        if docker container inspect "$CONTAINER_ID" >/dev/null 2>&1; then
            docker rm "$CONTAINER_ID"
        fi
    fi
    echo "Deployment stopped."
    exit 0
fi

"$WS/container" restart --name "$NAME"
[ "$(docker container ls -q --filter "name=^/${NAME}$")" ] || {
    echo "Container $NAME failed to start; deployment was not launched." >&2
    exit 1
}
tmuxinator start --no-attach -p "$WS/tmux/memo/.deployment.yaml"
tmux has-session -t "=$SESSION"
flock -u 9
exec 9>&-
echo "Deployment restarted: $SESSION"
if $ATTACH; then
    if [ -n "${TMUX:-}" ]; then
        exec tmux switch-client -t "=$SESSION"
    else
        exec tmux attach-session -t "=$SESSION"
    fi
fi
