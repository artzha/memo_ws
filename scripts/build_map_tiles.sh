#!/bin/bash
# Build offline vector map tiles for webviz's Map tab: Austin, cut from the
# Texas OSM extract that scripts/download_osm_texas.sh downloads, rendered to
# OpenMapTiles-schema z/x/y.pbf tiles in data/tiles/austin/, plus the label
# font glyphs in data/tiles/fonts/. Run inside the container (osmium,
# tilemaker). scripts/serve_webviz.py serves the result.
#
#   scripts/build_map_tiles.sh            # build (skips finished steps)
#   scripts/build_map_tiles.sh --force    # rebuild the tiles
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(realpath "$THIS_DIR/..")"
PBF="${OSM_PBF:-$WS/data/osrm/texas_foot_mld/texas-latest.osm.pbf}"
TILES="$WS/data/tiles"
NAME=austin
# Austin metro: Round Rock to Buda, Lake Travis to Manor (minlon,minlat,maxlon,maxlat).
BBOX="${TILE_BBOX:--98.05,30.05,-97.45,30.60}"
OUT="$TILES/$NAME"
EXAMPLES=/usr/share/doc/tilemaker/examples
FONT="Noto Sans Regular"
FONT_URL="https://raw.githubusercontent.com/protomaps/basemaps-assets/main/fonts"

force=0
for arg in "$@"; do
    case "$arg" in
        --force) force=1 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

for tool in osmium tilemaker python3 curl; do
    command -v "$tool" >/dev/null || { echo "$tool not found: run inside the container" >&2; exit 1; }
done
[ -f "$PBF" ] || { echo "$PBF not found: run scripts/download_osm_texas.sh first" >&2; exit 1; }
[ -f "$EXAMPLES/process-openmaptiles.lua" ] || { echo "tilemaker examples missing in $EXAMPLES" >&2; exit 1; }

mkdir -p "$TILES"
[ "$force" = 1 ] && rm -rf "$OUT" "$TILES/$NAME.osm.pbf"

if [ ! -f "$TILES/$NAME.osm.pbf" ]; then
    echo "Cutting $BBOX out of $PBF"
    osmium extract --bbox "$BBOX" --strategy smart --overwrite -o "$TILES/$NAME.osm.pbf" "$PBF"
fi

if [ ! -f "$OUT/metadata.json" ]; then
    # tilemaker's OpenMapTiles config, minus the layers that need Natural Earth /
    # coastline shapefiles (inland Austin needs neither), with uncompressed tiles
    # so a plain static server can serve them.
    cfg="$TILES/tilemaker-config.json"
    python3 - "$EXAMPLES/config-openmaptiles.json" "$cfg" "$NAME" "$BBOX" <<'EOF'
import json, sys
src, dst, name, bbox = sys.argv[1:]
c = json.load(open(src))
c["layers"] = {k: v for k, v in c["layers"].items() if "source" not in v}
s = c["settings"]
s["compress"] = "none"
s["name"] = name
s["filemetadata"]["tiles"] = [f"/tiles/{name}/{{z}}/{{x}}/{{y}}.pbf"]
s["filemetadata"]["bounds"] = [float(v) for v in bbox.split(",")]
json.dump(c, open(dst, "w"), indent=1)
EOF
    rm -rf "$OUT" && mkdir -p "$OUT"
    tilemaker --input "$TILES/$NAME.osm.pbf" --output "$OUT" --bbox "$BBOX" \
        --config "$cfg" --process "$EXAMPLES/process-openmaptiles.lua"
fi

# tilemaker 2.4 can emit zero bounds for directory output. Repair older packs
# without rebuilding their tiles, and make the TileJSON URLs HTTP-root-relative.
python3 - "$OUT/metadata.json" "$BBOX" "$NAME" <<'EOF'
import json, sys
from pathlib import Path
path, bbox, name = sys.argv[1:]
path = Path(path)
m = json.loads(path.read_text())
before = json.dumps(m, sort_keys=True)
b = m.get("bounds", [])
if not isinstance(b, list) or len(b) != 4 or not (b[0] < b[2] and b[1] < b[3]):
    m["bounds"] = [float(v) for v in bbox.split(",")]
m["tiles"] = [f"/tiles/{name}/{{z}}/{{x}}/{{y}}.pbf"]
if json.dumps(m, sort_keys=True) != before:
    path.write_text(json.dumps(m))
EOF

# Label glyphs (Latin ranges) for the map style's street and place names.
fontdir="$TILES/fonts/$FONT"
mkdir -p "$fontdir"
for range in 0-255 256-511 512-767 768-1023 7680-7935 8192-8447; do
    [ -s "$fontdir/$range.pbf" ] && continue
    curl -fsSL --retry 3 -o "$fontdir/$range.pbf" "$FONT_URL/${FONT// /%20}/$range.pbf"
done

echo "Tiles: $OUT ($(find "$OUT" -name '*.pbf' | wc -l) tiles, $(du -sh "$OUT" | cut -f1))"
