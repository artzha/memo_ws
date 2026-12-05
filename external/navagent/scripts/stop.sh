#!/usr/bin/env bash
# Stop the NavAgent stack on the host: ROS/policy processes, tmux sessions, and containers.
set -euo pipefail

NAVAGENT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE_DIR=$(cd -- "$NAVAGENT_DIR/../.." && pwd)

navagent_container="${NAVAGENT_CONTAINER_NAME:-navagent}"
workspace_container=$("$WORKSPACE_DIR/container" name)
config_container=$(<"$WORKSPACE_DIR/config/name")
# socket:session pairs driven by the containers stopped here.
sessions=(navagent:navagent default:memo_deployment)
keep_containers=false
dry_run=false

usage() {
    echo "Usage: $0 [--keep-containers] [--dry-run]"
    echo "Interrupts ROS and NavAgent processes, closes the NavAgent and stock deployment"
    echo "tmux sessions, then stops the active deployment container(s)."
    echo "--keep-containers stops processes and tmux sessions but leaves containers running."
    echo "--dry-run prints what would be stopped without changing anything."
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --keep-containers) keep_containers=true ;;
        --dry-run) dry_run=true ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

if [[ -n "${IN_CONTAINER_NAME:-}" || -f /.dockerenv ]]; then
    echo "Run this script on the host, outside the containers it stops." >&2
    exit 1
fi
if [[ -n "${TMUX:-}" ]]; then
    current="$(basename "${TMUX%%,*}"):$(tmux display-message -p '#S')"
    for entry in "${sessions[@]}"; do
        if [[ "$current" == "$entry" ]]; then
            echo "Run from a terminal outside tmux session ${entry#*:}; this script closes it." >&2
            exit 1
        fi
    done
fi
docker info >/dev/null

run() {
    if $dry_run; then echo "  would run: $*"; else "$@"; fi
}

is_running() {
    [[ "$(docker container inspect -f '{{.State.Running}}' "$1" 2>/dev/null || true)" == "true" ]]
}

# Workload PIDs in a container. docker top is container-scoped even with --pid=host,
# unlike pkill, which would also match unrelated host jobs.
workload_pids() {
    local name=$1 init pid command
    init=$(docker container inspect -f '{{.State.Pid}}' "$name")
    docker top "$name" -eo pid,comm | while read -r pid command; do
        [[ "$pid" =~ ^[0-9]+$ && "$pid" != "$init" ]] || continue
        case "$command" in bash|sh|sleep|tini|docker-init) continue ;; esac
        echo "$pid"
    done
}

# Deduplicate target containers (including legacy navagent-gemini-live if still running).
declare -A seen=()
containers=()
for candidate in "$navagent_container" "$workspace_container" "$config_container" navagent-gemini-live; do
    if [[ -n "$candidate" && -z "${seen[$candidate]:-}" ]] && is_running "$candidate"; then
        seen[$candidate]=1
        containers+=("$candidate")
    fi
done

# 1. SIGINT first so launch files, drivers, and bag recorders flush and exit cleanly.
pids=()
for name in "${containers[@]}"; do
    mapfile -t found < <(workload_pids "$name")
    if [[ ${#found[@]} -gt 0 ]]; then
        echo "Interrupting ${#found[@]} processes in $name ..."
        pids+=("${found[@]}")
    fi
done
if [[ ${#pids[@]} -gt 0 ]]; then
    run kill -INT "${pids[@]}" 2>/dev/null || true
    if ! $dry_run; then
        alive=false
        for _ in $(seq 20); do
            alive=false
            for pid in "${pids[@]}"; do
                if kill -0 "$pid" 2>/dev/null; then
                    alive=true
                    break
                fi
            done
            $alive || break
            sleep 0.5
        done
        if $alive; then
            echo "Some processes ignored SIGINT after 10 s; stopping anyway."
        fi
    fi
fi

# 2. Close tmux sessions whose panes ran those processes.
for entry in "${sessions[@]}"; do
    socket=${entry%%:*}
    session=${entry#*:}
    if tmux -L "$socket" has-session -t "=$session" 2>/dev/null; then
        echo "Closing tmux session $session ..."
        run tmux -L "$socket" kill-session -t "=$session"
    fi
done

# 3. Stop and remove containers unless --keep-containers was requested.
if $keep_containers; then
    echo "Leaving containers running: ${containers[*]:-none}"
else
    for name in "${containers[@]}"; do
        echo "Stopping container $name ..."
        run docker stop --timeout 20 "$name"
        if ! $dry_run && docker container inspect "$name" >/dev/null 2>&1; then
            docker rm "$name" >/dev/null
        fi
    done
fi

if $dry_run; then
    echo "Dry run: nothing was stopped."
else
    echo "NavAgent stack stopped."
fi
