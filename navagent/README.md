# NavAgent

NavAgent runs an OpenAI, Anthropic or Gemini vision model through the same ROS navigation interface as MEMO. The supplied deployment is for Spot. A field mission can span many decisions. Each decision uses the latest camera history, local route and odometry, and returns one short trajectory. Graph navigation tracks progress on the OSRM route across decisions.

## Select a planner

Build the add-on once inside a populated MEMO deployment workspace. Setup builds pinned commits from the `dsp/memo_nav_agent` branches of `amrl_msgs`, `graph_navigation` and `webviz` in private checkouts under `build/navagent`. It uses commits already present in `src/` when available, otherwise it fetches the branch from the corresponding origin. The commit pins live in `scripts/setup_navagent.sh`. The Python policy has its own environment.

The branches currently live in the development workspace. To build in a second workspace before publication, run the following from its root, using the path to the workspace that owns the branches.

```bash
branch_workspace=/path/to/workspace/with/navagent-branches
for package in amrl_msgs graph_navigation webviz; do
    git -C "src/$package" fetch "$branch_workspace/src/$package" \
        refs/heads/dsp/memo_nav_agent:refs/heads/dsp/memo_nav_agent
done
```

Then build and check the route data.

```bash
./container cmd 'scripts/setup_navagent.sh'
./container cmd 'scripts/download_osm_texas.sh --check'
```

From a host terminal in the deployed workspace, start **one** profile. The NavAgent example below selects OpenAI. Set `NAVAGENT_MODEL` to the provider's exact vision- and tool-capable model ID to override its default.

```bash
NAVAGENT_PROVIDER=openai NAVAGENT_MODEL=gpt-6.2-sol tmuxinator start -p tmux/memo/.navagent.yaml
```

| Trial arm | Selection | Model when no override is given | Policy port | Controller |
| --- | --- | --- | --- | --- |
| OpenAI | `NAVAGENT_PROVIDER=openai` | `gpt-6.2-sol` | 8003 | Stop and plan |
| Anthropic | `NAVAGENT_PROVIDER=anthropic` | `claude-sonnet-5-5` | 8003 | Stop and plan |
| Gemini | `NAVAGENT_PROVIDER=gemini` (NavAgent default) | `gemini-4-hydrogen` | 8003 | Stop and plan |
| Matched MEMO | `NAVAGENT_PROVIDER=memo` | Installed native MEMO checkpoint | 8001 | Stop and plan |
| Stock MEMO | `tmuxinator start -p tmux/memo/.deployment.yaml` | Installed native MEMO checkpoint | 8001 | Continuous replanning |

The first four arms all use `tmux/memo/.navagent.yaml`, the same `/navagent/motion_plan` action, the same dashboard, and the same controller. For matched MEMO, leave `NAVAGENT_MODEL` unset. The stock deployment uses `/memo/motion_plan` and remains the workspace default. The hosted adapters use the providers' native multimodal tool APIs. [OpenAI Responses](https://developers.openai.com/api/docs/guides/function-calling) · [Anthropic Messages](https://platform.claude.com/docs/en/models/overview) · [Gemini Interactions](https://aistudio.google.com/docs/interactions-overview)

Stop the current physical deployment before changing arms. Sit the robot and set the joystick to stopped, then run the following from a host terminal outside tmux.

```bash
navagent/stop.sh
```

The script sends SIGINT to the processes in `memo_ws` and `navagent-gemini-live` and gives them up to 10 s to exit. It closes the `navagent` and `memo_deployment` tmux sessions, then stops and removes both containers. It covers both NavAgent and the stock MEMO session. Use `--keep-containers` to leave the containers running for a faster restart, or `--dry-run` to list what it would stop.

## Credentials and missions

The **Robot** tab shows the provider and model fixed at launch. For a hosted model, enter its API key in the masked field and select **Save key**. The next plan picks it up. Each provider has a separate owner-only file under the ignored `data/navagent/` directory. The settings handler excludes request data from logs. Gemini can also use a key saved by the earlier Gemini harness. Supported environment variables are `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`). Local MEMO uses its installed engines.

Key entry is available on the robot's local dashboard. For remote entry, forward the port with `ssh -N -L 10273:127.0.0.1:10273 <robot-host>` and open [the Robot tab on localhost](http://127.0.0.1:10273/webviz.html#robot). The selected hosted provider receives the RGB frames, task, preferences and robot-relative geometry for that prediction.

In **Map**, select the destinations in order, enter an optional instruction and click **Plan Route**. In **Robot**, use **Send** for a text-only mission. **Clear** and **Reset** invalidate pending plans. The joystick arbiter controls autonomy.

In **Robot → Model trajectories**, compare the input route or direction hint, the robot’s past poses, and the predicted poses for one observation. Toggle a plotted series to rescale the view. Select a series under **Exact coordinates** to inspect its values, including yaw. **Pause inspector** holds that observation on screen while navigation continues. Older recordings show whichever series they contain.

## Compare field trials

Use the four stop-and-plan arms to compare policies under matched control. Define a course ID for a particular start, ordered destinations, instruction, preferences and success criterion. Repeat the same course on the same robot for each model. Start a fresh recording, wait for ROS bag subscriptions, send the mission, and stop the recording at the same outcome boundary each time.

```bash
# In the sourced deployment container, from the workspace root
python3 -m navagent.trials record data/trials/campus-openai-01 --course campus-loop-v1 --robot spot
# Press Ctrl-C when the trial ends. Record the supervisor's observed outcome.
python3 -m navagent.trials label data/trials/campus-openai-01 --outcome completed --interventions 0
python3 -m navagent.trials compare data/trials/campus-*
```

The recorder reads the active dashboard and backend, writes the selected model or native checkpoint and controller cadence to `trial.json`, and records a ROS MCAP under `bag/`. It includes camera and TF history, odometry, GPS, mission status, autonomy state, commands, planner status, and action outcomes. Use `record --stock-memo` when running the original continuous MEMO deployment. Every recording directory is new. Recording starts no mission.

`compare` writes one CSV row per trial with the observed outcome and intervention count, recording duration, total odometry x/y distance (including manual motion), controller-reported route waypoints reached and total for a single routed mission, published plan count, observed canceled and aborted actions, median inference time, and the provider-reported model revision when available. The latency median covers published plans. Keep the aborted and canceled counts alongside it when comparing models. A trial with no label is **unscored**. Use the bag to inspect route progress, takeovers, stale plans and individual decisions. A published plan alone does not establish that the robot reached the goal.

## Policy contract

All arms accept `amrl_msgs/action/MemoMotionPlan` with `task`, `route`, `goal` and `stamp`. Zero stamp selects the latest eligible image. The shared adapter returns the path in image-time `base_link`, `image_stamp`, `image_pose` in `odom`, and `inference_ms`.

* `observe()` supplies up to four 256×416 RGB views, oldest to current, sampled near −3, −2, −1 and 0 s. It includes measured view offsets, MEMO-formatted language and preferences, the 5×2 route window at −16, −8, 0, +8 and +16 m, and 16×4 past footprint poses sampled every 0.2 s.
* `step(actions)` submits 16 continuous `[x, y, z, yaw]` poses at +0.2 through +3.2 s in the fixed observation-time `base_footprint`. Positions use metres, yaw uses radians. The three hosted adapters share the briefing, observations, local MCP tools, waypoint validation, call budget and deadline. Each prediction has its own tool session. [Minimal-interface navigation paper](https://arxiv.org/pdf/2607.26148)
* Hosted tool calls use Gemini validated function calling or strict tools on OpenAI and Anthropic. Every provider receives the same nested numeric array format. OpenAI and Gemini receive exact array bounds for 16 poses of four numbers each. Claude’s strict API accepts the numeric types, and NavAgent enforces both lengths locally. Every accepted plan passes the same local shape and finiteness checks.
* In the matched controller the robot waits for measured standstill and a fresh frame, then tracks one accepted x/y trajectory. The defaults are a **1.5 s** maximum image age at admission, **5 s** action deadline, and **3.2 s** segment execution limit. A stalled path, reset or expiry stops execution. The next request uses an observation from the next stop.
* Hosted `/navagent/status` records the provider, requested model, reported model ID when available, number of tool turns, per-turn times, inference time and original image stamp. Hydrogen retains its original low thinking setting. Other model IDs use their provider's default reasoning settings. `GET /health` on the policy port reports model dimensions. The stock MEMO server reports its native checkpoint there.

The core model runtime works on the MEMO observation and waypoint format. Deploying it on another robot requires that robot's frames, odometry, RGB stream, controller and arbitration to satisfy the ROS adapter contract.

## Verify before a supervised run

For a **live latency check**, leave autonomy disabled, supply the normal cameras, TF and odometry, and use the selected policy and adapter. For planner-only bring-up, export the provider/model in the host terminals, then run the following in separate terminals.

```bash
./container cmd --navagent 'navagent/run.sh dashboard'
./container cmd --navagent 'navagent/run.sh policy'
./container cmd --navagent-selection 'navagent/run.sh adapter'
./container cmd 'python3 navagent/measure_latency.py --samples 5 --timeout 5'
```

The probe sends planning actions directly and measures camera capture to caller receipt on the controller clock. It exits unsuccessfully on a stale plan or action failure. Run it on the intended robot connection for each model.

For **offline verification**, use the deployment image with loopback-only networking, the ROS installation and a Spot MCAP bag mounted. The tests exercise provider-specific HTTP exchanges and the real local MCP tools using fixture responses. The parity replay starts two ROS adapters and deterministic policy endpoints and compares request bytes, all 16 poses, timestamps and visualizations.

```bash
source install/setup.bash
source build/navagent/install/local_setup.bash
build/navagent/venv/bin/python -m pytest -q navagent/tests
python3 navagent/tests/replay_parity.py /path/to/spot_mcap_bag
TEST_OSRM_FILE="$PWD/data/osrm/texas_foot_mld/texas-latest.osrm" \
  python3 build/navagent/src/graph_navigation/test/gps_memo_pipeline_test.py --stop-and-go
python3 build/navagent/src/webviz/test/gps_task_ros_test.py
```
