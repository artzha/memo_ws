# NavAgent

NavAgent runs an OpenAI, Anthropic, or Gemini vision-language model through the same ROS 2 interface as MEMO (`amrl_msgs/action/MemoMotionPlan` on `/memo/motion_plan`), using Spot's stock asynchronous continuous waypoint planning stack (`graph_navigation` + `webviz` + `memo_deployment`).

## Quick start

### 1. Set up the Python environment

Run once inside the deployment container from a populated MEMO workspace (no separate C++ overlay build is required):

```bash
./container cmd 'external/navagent/scripts/setup.sh'
./container cmd 'scripts/download_osm_texas.sh --check'
```

### 2. Launch the entire stack via tmuxinator

From a host terminal in the workspace root, start the unified single-container session:

```bash
# Default (Gemini)
tmuxinator start -p external/navagent/tmux/navagent.yaml

# Select OpenAI with a specific model ID and local SHA-256 query cache
NAVAGENT_PROVIDER=openai NAVAGENT_MODEL=gpt-6.2-sol \
  NAVAGENT_CACHE_DIR=data/navagent/cache \
  tmuxinator start -p external/navagent/tmux/navagent.yaml

# Select OpenAI GPT-6.2 Astra (or shorthand NAVAGENT_MODEL=gpt-astra) with reasoning effort
NAVAGENT_PROVIDER=openai NAVAGENT_MODEL=gpt-6.2-astra NAVAGENT_REASONING_EFFORT=low \
  tmuxinator start -p external/navagent/tmux/navagent.yaml

# Headless (no local Firefox kiosk) + av_recorder enabled
NAVAGENT_KIOSK=0 NAVAGENT_RECORD=1 \
  tmuxinator start -p external/navagent/tmux/navagent.yaml
```

| Arm | Selection | Default model | Policy port | Action & controller |
| --- | --- | --- | --- | --- |
| Gemini (default) | `NAVAGENT_PROVIDER=gemini` | `gemini-4-hydrogen` | `8003` | `/memo/motion_plan` (async continuous) |
| OpenAI | `NAVAGENT_PROVIDER=openai` | `gpt-6.2-sol` | `8003` | `/memo/motion_plan` (async continuous) |
| Anthropic | `NAVAGENT_PROVIDER=anthropic` | `claude-sonnet-5-5` | `8003` | `/memo/motion_plan` (async continuous) |
| Native MEMO | `NAVAGENT_PROVIDER=memo` | Installed MEMO checkpoint | `8001` | `/memo/motion_plan` (async continuous) |

Environment options recognized by `external/navagent/tmux/navagent.yaml`:

- `NAVAGENT_CONTAINER_NAME`: Docker container name (default `navagent`, built from the `memo_ws` image).
- `NAVAGENT_PROVIDER`: `gemini` (default), `openai`, `anthropic`, or `memo`.
- `NAVAGENT_MODEL`: exact vision- and tool-capable model ID or alias (e.g. `gpt-astra` → `gpt-6.2-astra`; unset for `memo`).
- `NAVAGENT_REASONING_EFFORT`: optional provider reasoning/thinking effort:
  - OpenAI (`reasoning.effort`): `none`, `low`, `medium`, `high`, `xhigh`, `max` (`none` rejected on `*-astra` models).
  - Gemini (`generation_config.thinking_level`): `minimal`, `low`, `medium`, `high`, `xhigh` (`minimal` rejected on `gemini-4-*`; `gemini-4-hydrogen` defaults to `low` when unset).
  - Anthropic (`thinking.type=adaptive` + `output_config.effort`): `low`, `medium`, `high`, `xhigh`, `max`.
- `NAVAGENT_TIMEOUT_S`: planning deadline in seconds (default `60`). Synchronized across the policy server, ROS adapter (`+2 s`), and `graph_navigation`.
- `NAVAGENT_CACHE_DIR`: optional directory for SHA-256 content-addressed response caching.
- `NAVAGENT_TRAJECTORY_LOG`: override default JSONL path under `data/navagent/trajectories/`.
- `NAVAGENT_KIOSK`: `1` (default, launches Firefox ESR kiosk) or `0` (headless / SSH port-forward only).
- `NAVAGENT_RECORD`: `0` (default) or `1` (adds `av_recorder` to the `drivers` window).
- `NAVAGENT_CALIBRATION_DIR`: calibration directory (default `data/calibration/results/mission_20261107`).
- `NAVAGENT_VELODYNE_IP`: VLP-16 IP address (default `192.168.50.201`).

When launched from a git worktree, `./container` automatically reuses the base `memo_ws` image under the `navagent` container name and mounts the primary workspace's `data/{osrm,tiles,calibration,...}` and `install/` underlay read-only so all drivers and NavAgent nodes run inside one unified container.

### 3. Stop the stack cleanly

Sit the robot and set the joystick to stopped, then run from a host terminal outside tmux:

```bash
external/navagent/scripts/stop.sh
```

Use `--keep-containers` to leave the container running for faster restarts, or `--dry-run` to preview what would be stopped.

## Credentials

API keys are **never saved to disk**. Hosted providers read keys from:
1. Environment variables: `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` (propagated automatically into the policy container by `tmuxinator` / `exec.sh`).
2. In-memory session update via the local dashboard on `:10273` (`POST /navagent/api-key` forwards the key over loopback to the running policy server's RAM; it is cleared when the policy stops). For remote access, forward the port with `ssh -N -L 10273:127.0.0.1:10273 <robot-host>`.

## VLM query caching, logging, and ROS 2 replay

Every VLM query is automatically recorded on disk and bridged to ROS 2 for replay:

1. **Append-only JSONL query log (always on by default)**:
   Written to `data/navagent/trajectories/<UTC_TIMESTAMP>_<provider>_<model>.jsonl` (disable with `--no-trajectory-log`). Each line stores the observation context, raw multi-turn provider responses, thinking traces, tool calls/results, base64 RGB views, waypoints, timing, `query_hash`, and partial turns on errors. Raw traces stay strictly on disk and are never sent over HTTP or published to `/memo/status` / `/memo/ui_frame`.
2. **Optional SHA-256 content-addressed response cache**:
   Set `NAVAGENT_CACHE_DIR=data/navagent/cache` (or pass `--cache-dir`) to cache validated plans keyed by SHA-256 of `(provider, model, system_instruction, observation)`. Identical replay observations return immediately from disk (`cache_hit: true`) without making remote API calls or requiring an API key.
3. **ROS 2 replay message (`amrl_msgs/msg/ForesightPlannerMsg` on `/memo/vlm_plan`)**:
   Launched automatically alongside `motion_planner` in `external/navagent/launch/motion_planner.launch.py`. It correlates `/memo/plan`, `/memo/status` (which carries compact `thinking_text`, `motion_text`, `cache_hit`, and `query_hash`), and `/memo/plan_image/compressed` by `image_stamp`, publishing `ForesightPlannerMsg` (`path`, `thinking_text`, `motion_text`, `reason`, `verdict`, `motion_image`, and `goal_command` when built in `amrl_msgs`) on `/memo/vlm_plan`.

You can also replay any saved JSONL query log directly back onto ROS 2:

```bash
./container cmd 'build/navagent/venv/bin/navagent-vlm-plan replay data/navagent/trajectories/<file>.jsonl --rate 1.0'
```

## Field trials

Record, label, and compare supervised field trials inside the container (recordings automatically include `/memo/vlm_plan` and `/memo/plan_image/compressed`):

```bash
build/navagent/venv/bin/navagent-trials record data/trials/campus-openai-01 --course campus-loop-v1 --robot spot
build/navagent/venv/bin/navagent-trials label data/trials/campus-openai-01 --outcome completed --interventions 0
build/navagent/venv/bin/navagent-trials compare data/trials/campus-*
```

## Closed-loop simulation (`memo_sim` / SidewalkBench-GS)

You can evaluate NavAgent in closed loop inside Isaac Sim / Isaac Lab (`src/memo/memo_sim`) without a ROS 2 build or forwarding API keys into the simulator container. `navagent-sim-policy` (`navagent/sim_server.py`) runs on the host on `127.0.0.1:8003`, and the Isaac Sim container connects over `--network host` via `policy=navagent`:

```bash
# Terminal 1 (host GPU node, from memo_ws root):
external/navagent/scripts/setup.sh --sim              # once (no ROS 2 install/setup.bash required)
export GEMINI_API_KEY=...                             # or OPENAI_API_KEY / ANTHROPIC_API_KEY
NAVAGENT_PROVIDER=gemini NAVAGENT_CACHE_DIR="$MEMO_WORK_DIR/navagent/cache" \
  external/navagent/scripts/serve_sim.sh

# Terminal 2 (inside src/memo research container):
cd src/memo
./container cmd 'python scripts/sim/run.py --config-name sbgs_runner policy=navagent'
```

See `src/memo/docs/sidewalkbench_integration.md` for replan-gate tuning, fixed-interval fallback, and Viser evaluation controls.

## Verification

Run the offline unit test suite inside the container:

```bash
build/navagent/venv/bin/python -m pytest -q external/navagent/tests
```

Measure live `/memo/motion_plan` latency on Spot without commanding motion:

```bash
build/navagent/venv/bin/navagent-latency --samples 5 --timeout 60
```

Run the side-by-side ROS adapter parity check against a recorded Spot MCAP bag (in a `--network none` container):

```bash
python3 external/navagent/tests/replay_parity.py /path/to/spot_mcap_bag
```
