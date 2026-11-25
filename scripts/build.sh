#!/usr/bin/env bash
# Keep colcon's Python symlink installs compatible with the model environment.
set -euo pipefail
workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$workspace"
export COLCON_DEFAULTS_FILE="${COLCON_DEFAULTS_FILE:-$workspace/colcon_defaults.yaml}"

# New setuptools releases removed the develop --editable option used by colcon.
# Use a workspace-local build dependency rather than changing model dependencies.
if ! python3 -c 'import sys; from setuptools.command.develop import develop; sys.exit(not any(option[0].rstrip("=") == "editable" for option in develop.user_options))'; then
    build_tools="$workspace/build/.colcon-python"
    if [[ ! -f "$build_tools/setuptools/__init__.py" ]]; then
        python3 -m pip install --no-deps --target "$build_tools" setuptools==79.0.1
    fi
    export PYTHONPATH="$build_tools${PYTHONPATH:+:$PYTHONPATH}"
fi
exec colcon build --symlink-install "$@"
