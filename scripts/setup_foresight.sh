#!/usr/bin/env bash
# Install foresight from the bind-mounted checkout into the container's system python (Dockerfile.thor_foresight).
#
# Editable and without deps: foresight's pyproject pins the research stack (torch 2.9.1, numpy<2, vllm), none of
# which applies here. Its runtime deps are baked into the image under /etc/memo/constraints.txt.
#
# /etc/profile.d/zz-zforesight.sh runs this with --if-needed on every login shell; it returns immediately once
# this container is set up, and reinstalls when pyproject.toml changes. Run it by hand to force a reinstall.
set -euo pipefail

WS="${ROS_WORKSPACE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
FORESIGHT="$WS/src/foresight_public"
# Container-local, so a fresh (--rm) container installs again.
STAMP=/var/tmp/foresight-setup.stamp

if [ ! -f "$FORESIGHT/pyproject.toml" ]; then
  echo "setup_foresight: no foresight checkout at $FORESIGHT; skipping." >&2
  exit 0
fi

key="$(sha256sum "$FORESIGHT/pyproject.toml" | cut -d' ' -f1)"

# Several shells start at once under tmux; only one installs.
exec 9>"$STAMP.lock"
flock 9

if [ "${1:-}" = "--if-needed" ] && [ "$(cat "$STAMP" 2>/dev/null)" = "$key" ]; then
  exit 0
fi

echo "setup_foresight: installing foresight from $FORESIGHT into /usr/bin/python3 ..."
as_root=()
[ "$(id -u)" -ne 0 ] && as_root=(sudo -n env HOME=/root UV_CACHE_DIR=/root/.cache/uv)
if ! "${as_root[@]}" uv pip install --quiet --system --break-system-packages --python /usr/bin/python3 \
    --no-deps --editable "$FORESIGHT"; then
  echo "setup_foresight: install failed; rerun $0 once the cause is fixed." >&2
  exit 1
fi

echo "$key" > "$STAMP"
echo "setup_foresight: done."
