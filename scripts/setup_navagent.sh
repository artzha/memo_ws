#!/usr/bin/env bash
# Build a separate ROS overlay and Python environment for the NavAgent profile.
set -eo pipefail
workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$workspace"
if [[ ! -r "$workspace/install/setup.bash" ]]; then
    echo "Build the base MEMO workspace in this deployment container before installing NavAgent." >&2
    exit 1
fi
overlay="$workspace/build/navagent"
packages=(amrl_msgs graph_navigation webviz)
mkdir -p "$overlay"
exec 9>"$overlay/setup.lock"
flock -n 9 || { echo "Another NavAgent build is running in this workspace." >&2; exit 1; }
staging=$(mktemp -d "$overlay/sources.XXXXXXXX")
trap 'test -z "$staging" || rm -rf -- "$staging"' EXIT

# Pin the branch revisions so every trial uses the same ROS controller and dashboard.
branch=dsp/memo_nav_agent
declare -A revisions=(
    [amrl_msgs]=bb88b20919617521a22e2fb218ec4b216f1800fa
    [graph_navigation]=00e1fdc448f49223af67cd34247d7b9f35bf569e
    [webviz]=7dce18a095ff937db90c4546f86ec5a8d402a284
)

# Webviz builds into its source tree, so keep all three checkouts in the overlay.
for package in "${packages[@]}"; do
    input="$workspace/src/$package"
    target="$staging/$package"
    revision=${revisions[$package]}
    [[ -e "$input/.git" ]] || {
        echo "Missing $input. Run scripts/checkout.sh first." >&2
        exit 1
    }
    git init -q "$target"
    if git -C "$input" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$target" fetch -q --depth=1 "$input" "$revision"
    else
        upstream=$(git -C "$input" remote get-url origin)
        git -C "$target" fetch -q "$upstream" "refs/heads/$branch"
        git -C "$target" merge-base --is-ancestor "$revision" FETCH_HEAD || {
            echo "$package branch $branch does not contain the pinned revision $revision." >&2
            exit 1
        }
    fi
    git -C "$target" checkout -q --detach "$revision"
done

# Reuse the base workspace's initialized Webviz submodules for offline builds.
# Git checks out the exact submodule revisions recorded in the Webviz commit.
git -C "$staging/webviz" submodule init
submodule_config=()
for path in src/shared src/config_reader; do
    local_module="$workspace/src/webviz/$path"
    if [[ -e "$local_module/.git" ]]; then
        submodule_config+=(-c "submodule.$path.url=$local_module")
    fi
done
git -C "$staging/webviz" -c protocol.file.allow=always "${submodule_config[@]}" \
    submodule update --recursive

# Only this script's generated source copies are replaced on an incremental build.
rm -rf -- "$overlay/src"
mv "$staging" "$overlay/src"
staging=

# Base dependencies and installed MEMO adapter come from the normal workspace.
source "$workspace/install/setup.bash"
printf '{}\n' > "$overlay/colcon-defaults.yaml"
COLCON_DEFAULTS_FILE="$overlay/colcon-defaults.yaml" colcon --log-base "$overlay/log" build \
    --base-paths "$overlay/src" --packages-select "${packages[@]}" \
    --build-base "$overlay/build" --install-base "$overlay/install" \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF

python3 -m venv --system-site-packages "$overlay/venv"
"$overlay/venv/bin/python" -m pip install -e "$workspace/navagent"
echo "NavAgent deployment is ready. Launch tmux/memo/.navagent.yaml from $workspace."
