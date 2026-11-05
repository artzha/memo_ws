#!/bin/bash
# Open webviz full-screen on the robot's local display, on the Sensor Health
# tab. Runs in the container (Firefox ESR, X11 through the mounted socket and
# gdm cookie) or on the host. Loads the page from
# scripts/serve_webviz.py (offline map tiles), falling back to the file when
# that server is down; the page keeps reconnecting to the websocket.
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

# A dedicated profile so the dashboard opens as its own window even when
# another Firefox is running. Snap Firefox can only write under ~/snap/firefox.
if [ -d "$HOME/snap/firefox" ]; then
    PROFILE="$HOME/snap/firefox/common/memo-dashboard"
else
    PROFILE="$HOME/.cache/memo-dashboard-firefox"
fi
mkdir -p "$PROFILE"

QUERY="host=$HOST&port=$PORT&autoconnect=1#$TAB"
if up "$HOST" "$HTTP_PORT"; then
    URL="http://$HOST:$HTTP_PORT/webviz.html?$QUERY"
else
    echo "serve_webviz.py not reachable on $HOST:$HTTP_PORT; opening the file (online map tiles)"
    URL="file://$PAGE?$QUERY"
fi
echo "Opening $URL"
exec "$FIREFOX" --new-instance --profile "$PROFILE" $KIOSK "$URL"
