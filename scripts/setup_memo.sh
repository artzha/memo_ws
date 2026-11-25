#!/usr/bin/env bash
# Register the bind-mounted checkout in the container's system Python, offline.
# Deployment dependencies, pymlg and Hatchling live in the image. Python edits
# are visible immediately to new processes; no reinstall is needed.
#
# Login shells use --if-needed (serialized for tmux). Run without arguments to
# refresh editable metadata, or with --deps while connected to update dependencies
# in an older/running container. --deps changes are lost on container recreation;
# bake dependency updates into the image before deploying offline.
set -euo pipefail

WS="${ROS_WORKSPACE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MEMO="$WS/src/memo"
REQS="$MEMO/memo_deployment/requirements.txt"
PYMLG="$MEMO/external/pymlg"
CONSTRAINTS=/etc/memo/constraints.txt
# Container-local, so a fresh (--rm) container installs again.
STAMP=/var/tmp/memo-setup.stamp

case "${1:-}" in
  ""|--if-needed|--deps) ;;
  *) echo "Usage: $0 [--if-needed|--deps]" >&2; exit 2 ;;
esac

if [ ! -f "$MEMO/pyproject.toml" ]; then
  echo "setup_memo: no memo checkout at $MEMO; skipping." >&2
  exit 0
fi

key="$(cat "${BASH_SOURCE[0]}" "$REQS" "$MEMO/pyproject.toml" 2>/dev/null; git -C "$PYMLG" rev-parse HEAD 2>/dev/null || true)"
key="$(printf '%s' "$key" | sha256sum | cut -d' ' -f1)"

# Several shells start at once under tmux; only one installs.
exec 9>"$STAMP.lock"
flock 9

if [ "${1:-}" = "--if-needed" ] && [ "$(cat "$STAMP" 2>/dev/null)" = "$key" ]; then
  exit 0
fi

echo "setup_memo: installing memo from $MEMO into /usr/bin/python3 ..."
as_root=()
[ "$(id -u)" -ne 0 ] && as_root=(sudo -n env HOME=/root UV_CACHE_DIR=/root/.cache/uv)
uv_pip() {
  "${as_root[@]}" uv pip install --quiet --system --break-system-packages --python /usr/bin/python3 "$@"
}
constraints=()
[ -f "$CONSTRAINTS" ] && constraints=(--constraint "$CONSTRAINTS")

# Network access is explicit, never part of opening a shell.
if [ "${1:-}" = "--deps" ]; then
  uv_pip "${constraints[@]}" -r "$REQS" hatchling editables pybind11 wheel requests
  if [ -f "$PYMLG/setup.py" ] || [ -f "$PYMLG/pyproject.toml" ]; then
    # Build from a copy to keep root-owned build artifacts off the host.
    tmp="$(mktemp -d)"
    trap '"${as_root[@]}" rm -rf "$tmp"' EXIT
    cp -r "$PYMLG/." "$tmp"
    rm -rf "$tmp/.git"
    "${as_root[@]}" env EIGEN3_INCLUDE_DIR=/usr/include/eigen3 \
      uv pip install --quiet --system --break-system-packages --python /usr/bin/python3 \
        --no-deps --no-build-isolation --reinstall-package pymlg "$tmp"
  else
    echo "setup_memo: missing pymlg; run git -C $MEMO submodule update --init external/pymlg" >&2
    exit 1
  fi
fi

if ! /usr/bin/python3 -c 'import hatchling, editables, pymlg' >/dev/null 2>&1; then
  echo "setup_memo: image is missing offline prerequisites." >&2
  echo "Rebuild docker/Dockerfile.thor_edgellm while connected, or run $0 --deps" >&2
  echo "while connected to prepare this running container only." >&2
  exit 1
fi

# --no-deps alone still permits downloads for an isolated build environment.
# Reuse the image's build backend, and explicitly disable network access.
if ! uv_pip --offline --no-deps --no-build-isolation --editable "$MEMO"; then
  echo "setup_memo: offline editable install failed; check the error above." >&2
  exit 1
fi

echo "$key" > "$STAMP"
echo "setup_memo: done (editable, offline)."
