# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A ROS 2 workspace (`memo_ws`) for deploying the memo VLA stack on a Boston Dynamics Spot with a Jetson payload (Thor, JetPack 7 / L4T R38; or Orin, JetPack 6). The tracked content is mainly infrastructure: the `./container` Docker wrapper, the Dockerfiles, DDS and colcon config, helper scripts, and a VLM runtime benchmark suite (`benchmark/`).

`src/` is **gitignored**. It is filled by `scripts/checkout.sh`, which clones separate repos: `src/memo` (artzha/memo, which has its own `CLAUDE.md`), `amrl_msgs`, `spot_ros2`, `k4a_ros`, `joystick`, and others. Commit changes to those packages in their own repos, not here. `worktrees/memo_*` are git worktrees of the memo repo (for example `memo_main` is origin/main and `memo_quant` is quantization work). They are not worktrees of this repo.

## Everything runs inside the container

Run builds, ROS, and benchmarks inside the container. Prefix one-off commands like this:

```bash
./container cmd 'COMMAND'          # starts the container if it isn't running
./container shell                  # interactive login shell
./container build                  # build image, then (re)start the container
./container stop | restart | rm
```

- The container name comes from `config/name` (`memo_ws`). Override it with `--name`, and pick an image with `--dockerfile`.
- On L4T R38 (Thor) the default Dockerfile is `docker/Dockerfile.thor_edgellm`. Elsewhere it is `docker/Dockerfile.orin`. The benchmark containers use their own names, for example `--name edgellm-thor` or `--name vllm-thor --dockerfile docker/Dockerfile.thor_vllm`.
- The workspace is bind-mounted at `/home/$USER/memo_ws`, and `--net=host` is set (`config/mounts`, `config/ports`). HF downloads go to `data/huggingface`.
- `./container` sets `SPOT_IP` from `config/spot_ip` (if present), `ORIN_IP` from the `wg0` interface, and `JETSON_POWER_MODE_*` from `nvpmodel`.
- The container runs as the host user and has passwordless sudo.
- Login shells in the Thor image source `/etc/profile.d/ros2.sh`, which loads ROS Jazzy and the workspace `install/setup.bash` and sets `COLCON_DEFAULTS_FILE`. They also source `/etc/profile.d/zz-memo.sh`, which runs `scripts/setup_memo.sh --if-needed` to pip-install `src/memo` in editable mode against the image's frozen constraints. Run `scripts/setup_memo.sh` by hand to force a reinstall.

## Building ROS packages

Run colcon from the workspace root inside the container:

```bash
colcon build                                   # == make build
colcon build --packages-select memo_deployment
make clean                                     # rm -rf build install log
```

`colcon_defaults.yaml` sets `base-paths` to an explicit package list. Plain discovery of `src/` is deliberately avoided because it would also pick up `foresight_public` and other checkouts. To add a package to the build, add it there. The file also skips the spot_ros2 GUI and example packages, builds Release, and sets `BUILD_TESTING=OFF`. The Thor image builds spot_ros2 / bosdyn in a separate `spot_build` stage under `/opt/bosdyn_ws`.

DDS uses CycloneDDS (`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, `CYCLONEDDS_URI=config/cyclonedds.xml`). The `cyclonedds_spot.xml` and `cyclonedds_laptop.xml` variants are in `config/`.

## Benchmarks (`benchmark/`)

These compare VLMs on vLLM and on TensorRT Edge-LLM with an identical workload: 40 COCO images at 336×224, 10 batches × 4 images, 512 max tokens, greedy decoding, thinking off. Run them from the repo root inside the matching container:

```bash
python3 -m benchmark.vllm.benchmark   [--models M ...] [--batches 1 --images-per-batch 4 --runs 1]
python3 -m benchmark.edgellm.benchmark [--precision fp16|nvfp4] [--rebuild-engines] [--skip-export]
python3 -m benchmark.edgellm.accuracy  [--precisions fp16 nvfp4] [--num-questions 1000]   # MMBench-EN
python3 -m benchmark.compare --vllm data/benchmarks/vllm/<ts> --edgellm data/benchmarks/edgellm/<ts>
```

- `common/` contains the shared workload config and CLI options (`config.py`), the tegrastats/RAM `ResourceMonitor` and report writers (`utils.py`), and the coordinator/worker loop that runs one process per model (`runner.py`). Each runtime package adds its own config and `run_model`.
- Both runtimes write `results.json`, `results.csv`, and `summary.md` with the same schema to `data/benchmarks/<runtime>/<timestamp>/`.
- Edge-LLM caches ONNX exports and engines in `data/edgellm/<model-slug>/{onnx,engines}`, with an `_nvfp4` suffix for NVFP4. Engines rebuild automatically when the build params change. A per-model `.foresight.lock` serializes concurrent runs. Never run two benchmarks at once, because they share the GPU and contaminate each other's timings. Per-family flags are in `MODEL_FAMILY_PROFILES` in `edgellm/config.py`.
- For a model's first Edge-LLM export, leave `HF_HUB_OFFLINE` unset because the exporter needs a full snapshot. After that, `HF_HUB_OFFLINE=1` is safe.
- NVFP4 engines on Thor with Edge-LLM 0.10.1 produce garbage output on both TensorRT 10.14.1 and 10.13.3. See `benchmark/edgellm/README.md` for what has been ruled out, and `benchmark/edgellm/diagnostics/` for the single-layer FP4 test scripts.

There is no test suite or linter configured for this repo's own code.

## Foresight (Edge-LLM)

Foresight (`src/foresight_public`, branch `edgellm`) runs in a derived image, so the base image is left alone. `docker/Dockerfile.thor_foresight` starts `FROM memo_ws` and adds Edge-LLM's Python runtime (built in `/opt/TensorRT-Edge-LLM/build_pybind`) and Foresight's deps under `/etc/memo/constraints.txt`. Build the base first, then run `./container build --name memo_foresight --dockerfile docker/Dockerfile.thor_foresight`. Use a different `--name`, or the derived image replaces the `memo_ws` tag it builds on. `scripts/setup_foresight.sh` installs foresight editable at login.

- `ros2 launch legged_deployment edgellm_server.launch.py` starts the `/generate` server on port 8002, since memo's server uses 8001. Pair it with `waypoint_planner_edgellm.yaml` (see `tmux/memo/.foresight-edgellm.yaml`). Engines are cached in `data/edgellm_serve/`.
- The grounding checkpoint goes in `checkpoints/waypoint_policy/` (`hf download ut-amrl/foresight-waypoint-policy gtpassthrough_xformer_kp384_48m.ckpt`). Planner config paths are relative to the workspace root.
- `src/foresight_public/scripts/benchmark/edgellm_parity.py` checks Edge-LLM inputs and outputs against the HF/vLLM preprocessing. The provider must keep qwen-vl-utils' resize and 2 fps, because Edge-LLM's defaults change the video grid and the timestamp tokens.
- The `ForesightPlannerSrv`/`ForesightPlannerMsg` messages come from `amrl_msgs` (cherry-picked onto `memo` from `artzha/foresight`).

## Other scripts

- `scripts/checkout.sh`: clone or pull the `src/` repos and apply fixups (COLCON_IGNORE on k4a_ros's vendored submodules, livox `package.xml`).
- `scripts/host_setup.sh`, `install_*.sh`: host-side setup (udev rules, SDKs). Run these on the host as root, not in the container.
- `tmux/memo/.tmuxinator.yaml`: the robot bring-up session. Every pane opens through `./container shell`.
- `tmux/memo/.deployment.yaml`: full memo deployment (`tmuxinator start -p tmux/memo/.deployment.yaml`). It starts the drivers (spot_driver, VLP16, Azure Kinect, phone GPS, joystick), memo's `edgellm_server` and the `/memo/motion_plan` action server, graph_navigation, and the webviz websocket. Every pane runs in the container (`pre_window`), including `scripts/open_dashboard.sh`, which opens webviz in the image's Firefox ESR, in kiosk mode on the local display, on the Sensor Health tab (`#health`, `#map` or `#robot`). X11 comes through the `/tmp/.X11-unix` and gdm Xauthority mounts in `config/mounts`.
- `scripts/download_osm_texas.sh`: run in the container. It builds the Texas pedestrian OSRM data (cbf `foot.lua`, MLD) into `data/osrm/texas_foot_mld/`, which graph_navigation's embedded libosrm loads. `--check` only runs a route query. OSRM lives in `/opt/osrm` in the Thor image.
- `scripts/build_map_tiles.sh`: run in the container. It cuts Austin out of the Texas extract and builds offline vector tiles plus label fonts into `data/tiles/` (about 75 MB). `scripts/serve_webviz.py` serves the page and tiles on :10273; the Map tab draws them with the MapLibre/Leaflet libraries vendored in `src/webviz/vendor/`, and falls back to online OSM tiles when the page is opened as a file.
- `scripts/check_bag_rates.py <bag> [--topics ...]`: run in the container. For each sensor topic in a recorded bag it reports the rate, dropped messages (gaps over 1.5× the median period, from header stamps), and how far stamps lag receive time. For GPS it also counts distinct fixes. With no `--topics` it checks the RGB-D, IMU, lidar, GPS and odometry topics.
- Sensor health is built into the webviz `websocket` node. It watches the `sensor_health` topic lists in `src/webviz/config/webviz_config.lua` (rate, age, kB/s), pushes them to the browser, and publishes them on `/diagnostics`.
