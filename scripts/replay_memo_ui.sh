#!/usr/bin/env bash
# Reproduce recorded MEMO display artifacts; inference and robot drivers are unnecessary.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 BAG [ros2 bag play options]" >&2
  exit 1
fi
memo_ui_bag=$1
shift
memo_ui_ws=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
memo_ui_pids=()
cleanup() {
  if ((${#memo_ui_pids[@]})); then
    kill "${memo_ui_pids[@]}" 2>/dev/null || true
    wait "${memo_ui_pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
ros2 run webviz websocket --use_sim_time --config_file="$memo_ui_ws/src/webviz/config/webviz_config.lua" &
memo_ui_pids+=("$!")
python3 "$memo_ui_ws/scripts/serve_webviz.py" &
memo_ui_pids+=("$!")
echo 'Open http://localhost:10273/webviz.html?autoconnect=1&replay=1#robot'
# Deliberately replay display outputs, not task/goal/velocity commands.
ros2 bag play "$memo_ui_bag" --clock --topics \
  /memo/ui_frame /memo/status /memo/preferences_state \
  /visualization /scan /localization /recording /phone/gps_heading \
  --qos-profile-overrides-path "$memo_ui_ws/src/av_recorder/config/qos_overrides.yaml" "$@"
