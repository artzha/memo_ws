#!/bin/bash
# Open webviz full-screen on the robot's local display, on the Sensor Health
# tab. Runs in the container (Firefox ESR, X11 through the mounted socket and
# gdm cookie) or on the host. Loads the page from
# scripts/serve_webviz.py (offline map tiles); the page keeps reconnecting to
# the websocket. Wait for HTTP rather than opening a file without tile access.
#
#   scripts/open_dashboard.sh [--tab health|map|robot] [--host IP] [--port N] [--http-port N] [--no-kiosk]
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(realpath "$THIS_DIR/..")"
PAGE="$WS/src/webviz/webviz.html"
TAB=health
HOST=localhost
PORT=10272
HTTP_PORT=10273
KIOSK=--kiosk

while [ $# -gt 0 ]; do
    case "$1" in
        --tab) TAB="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --http-port) HTTP_PORT="$2"; shift 2 ;;
        --no-kiosk) KIOSK=""; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -f "$PAGE" ] || { echo "$PAGE not found (scripts/checkout.sh)" >&2; exit 1; }
FIREFOX=$(command -v firefox-esr || command -v firefox || true)
[ -n "$FIREFOX" ] || { echo "no firefox-esr/firefox found (rebuild the image: ./container build)" >&2; exit 1; }

# The local X display, also when started from an ssh/tmux session.
export DISPLAY="${DISPLAY:-:0}"
if [ -z "${XAUTHORITY:-}" ] && [ -f "/run/user/$(id -u)/gdm/Xauthority" ]; then
    export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
fi

up() { (exec 3<>"/dev/tcp/$1/$2") 2>/dev/null; }
echo "Waiting for webviz on $HOST:$PORT ..."
for _ in $(seq 1 120); do
    up "$HOST" "$PORT" && break
    sleep 1
done

# The container image starts without Firefox's registry directory. Firefox ESR
# 153 fails with "Your Firefox profile cannot be loaded" instead of creating
# the missing parent itself. Create it as the container user, then let Firefox
# initialize and manage its default profile normally.
FIREFOX_REGISTRY="$HOME/.mozilla/firefox"
mkdir -p "$FIREFOX_REGISTRY"
chmod 700 "$HOME/.mozilla" "$FIREFOX_REGISTRY"

echo "Waiting for dashboard HTTP on $HOST:$HTTP_PORT ..."
for _ in $(seq 1 120); do
    up "$HOST" "$HTTP_PORT" && break
    sleep 1
done
up "$HOST" "$HTTP_PORT" || {
    echo "Dashboard HTTP unavailable; start scripts/serve_webviz.py before opening the dashboard." >&2
    exit 1
}

# Only one kiosk should own Firefox's default profile. This also makes manual
# retries harmless while the tmux-managed dashboard is already running.
mkdir -p "$HOME/.cache"
exec 9>"$HOME/.cache/memo-dashboard-firefox.lock"
if ! flock -n 9; then
    echo "Dashboard Firefox is already running; not starting a duplicate."
    exit 0
fi
if pgrep -x firefox-esr >/dev/null 2>&1; then
    echo "Firefox is already running; not starting a duplicate dashboard."
    exit 0
fi

QUERY="host=$HOST&port=$PORT&autoconnect=1#$TAB"
URL="http://$HOST:$HTTP_PORT/webviz.html?$QUERY"
echo "Opening $URL"
exec "$FIREFOX" $KIOSK "$URL"
