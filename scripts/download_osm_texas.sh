#!/bin/bash
# Build the Texas pedestrian (foot) OSRM dataset that graph_navigation's
# OSMPlanner loads, into data/osrm/texas_foot_mld/. Run inside the container
# (needs the osrm-* tools from the image). Re-running skips finished steps.
#
#   scripts/download_osm_texas.sh            # download + build + route check
#   scripts/download_osm_texas.sh --force    # rebuild from a fresh download
#   scripts/download_osm_texas.sh --check    # route check only
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(realpath "$THIS_DIR/..")"
OUT="${OSRM_DATA:-$WS/data/osrm/texas_foot_mld}"
PBF_URL="https://download.geofabrik.de/north-america/us/texas-latest.osm.pbf"
PROFILES_URL="https://github.com/fossgis-routing-server/cbf-routing-profiles.git"
BASE="$OUT/texas-latest"
# UT Austin campus, Speedway to the Tower: a short pedestrian route.
CHECK_COORDS="-97.7341,30.2849;-97.7360,30.2870"

force=0; check_only=0
for arg in "$@"; do
    case "$arg" in
        --force) force=1 ;;
        --check) check_only=1 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

for tool in osrm-extract osrm-partition osrm-customize osrm-routed curl; do
    command -v "$tool" >/dev/null || { echo "$tool not found: run inside the container (./container cmd ...)" >&2; exit 1; }
done

check_route() {
    local port=5099
    osrm-routed --algorithm mld --ip 127.0.0.1 --port "$port" "$BASE.osrm" >"$OUT/osrm-routed-check.log" 2>&1 &
    local pid=$!
    trap 'kill $pid 2>/dev/null || true' RETURN
    local reply=""
    for _ in $(seq 1 60); do
        reply=$(curl -sf "http://127.0.0.1:$port/route/v1/foot/$CHECK_COORDS?overview=false" || true)
        [ -n "$reply" ] && break
        sleep 1
    done
    if echo "$reply" | grep -q '"code":"Ok"'; then
        echo "Route check OK: $(echo "$reply" | grep -o '"distance":[0-9.]*' | head -1)"
    else
        echo "Route check FAILED (see $OUT/osrm-routed-check.log): $reply" >&2
        return 1
    fi
}

mkdir -p "$OUT"

# graph_navigation resolves osrm_file relative to its share dir, where its
# install links osrm_maps -> src/graph_navigation/osrm_maps; point that here
# (navigation_spot.lua: osrm_maps/texas_foot_mld/texas-latest.osrm).
GNAV="$WS/src/graph_navigation"
if [ -d "$GNAV" ] && [ ! -e "$GNAV/osrm_maps" ]; then
    ln -s "$(dirname "$OUT")" "$GNAV/osrm_maps"
    echo "Linked $GNAV/osrm_maps -> $(dirname "$OUT")"
fi

if [ "$check_only" = 1 ]; then check_route; exit; fi

if [ "$force" = 1 ]; then
    rm -f "$OUT"/texas-latest.osm.pbf "$OUT"/texas-latest.osrm*
fi

if [ ! -f "$BASE.osm.pbf" ]; then
    echo "Downloading $PBF_URL"
    curl -fL --retry 3 -o "$BASE.osm.pbf.part" "$PBF_URL"
    mv "$BASE.osm.pbf.part" "$BASE.osm.pbf"
fi

# cbf foot profile: the same pedestrian profile memo's route data was built with.
if [ ! -d "$OUT/cbf-routing-profiles" ]; then
    git clone --depth 1 "$PROFILES_URL" "$OUT/cbf-routing-profiles"
fi

if [ ! -f "$BASE.osrm.ebg" ]; then
    osrm-extract -p "$OUT/cbf-routing-profiles/foot.lua" "$BASE.osm.pbf"
fi
if [ ! -f "$BASE.osrm.partition" ]; then
    osrm-partition "$BASE.osrm"
fi
if [ ! -f "$BASE.osrm.mldgr" ]; then
    osrm-customize "$BASE.osrm"
fi

echo "OSRM dataset ready: $BASE.osrm"
check_route
