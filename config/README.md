# Offline Memo development (Thor)

The Thor image contains deployment dependencies, pymlg and the editable-build
backend. `./container shell` registers `src/memo` in `/usr/bin/python3` from the
mounted workspace without accessing package indexes, including in a fresh
container after `./container restart`.

Prepare once while connected (initialize pymlg first if needed):

```bash
git -C src/memo submodule update --init external/pymlg
./container build --dockerfile docker/Dockerfile.thor_edgellm
./container shell
```

Then edit Memo on the host as usual and restart the affected Python/ROS
process. Editable installation uses the checkout directly, so ordinary Python
changes need neither pip nor an image rebuild. For changes to package metadata
or package layout, refresh the registration inside the container:

```bash
scripts/setup_memo.sh
```

New third-party dependencies must be installed before going offline. Add them
to `src/memo/memo_deployment/requirements.txt` and rebuild the image while
connected; Docker can reuse the earlier Edge-LLM/ROS layers. Changes to pymlg's
native extension also need a rebuild. The build context includes only the
requirements file and pymlg, so ordinary Memo edits do not invalidate layers.

For an existing image, `scripts/setup_memo.sh --deps` inside the container
installs the prerequisites while connected, without rebuilding. This is only
for that running container: `./container` uses `docker run --rm`, so recreating
it discards these installs. Use the updated image for offline deployments that
need to survive container recreation. Shell startup never installs new
dependencies from the network.

# Deployment restart

MEMO is the default Spot profile. NavAgent adds OpenAI, Anthropic, Gemini and a local MEMO control for matched navigation trials. [NavAgent setup and profile selection](../external/navagent/README.md)

From a host terminal outside the deployment tmux session:

```bash
scripts/restart_deployment.sh              # clean restart and attach
scripts/restart_deployment.sh --no-attach  # clean restart in the background
scripts/restart_deployment.sh --stop-only  # clean shutdown only
```

This closes only the `memo_deployment` tmux session, interrupts processes in the
container named by `config/name`, and recreates that container. This removes
orphaned ROS nodes, model servers, recorder, webviz and browser processes that
can survive closing tmux. All jobs in that container are stopped. Bind-mounted
workspace files (including recordings, builds and models) remain on disk;
container-local changes are discarded. Other containers and tmux sessions are
left alone. The script does not build packages or rebuild the image.

# DDS configuration

`./container shell` and `./container cmd` select this workspace's
`config/cyclonedds.xml` through `CYCLONEDDS_URI`, including when entering an
already-running container. New Thor images also default to this file in their
ROS login profile. An explicit host `CYCLONEDDS_URI` overrides the wrapper's
default.

The default XML uses:

- `AllowMulticast=spdp`: multicast participant discovery, unicast topic data.
  This keeps camera images off the physical multicast transmit path.
- Automatic interface selection: Cyclone selects `enP2p1s0` on Thor, rather
  than requiring the old `eth0` name. Unicast to another process on this host
  uses the kernel's local route through loopback.
- A localhost discovery peer for local processes, and automatic participant
  indices up to 100.
- A requested 16 MiB UDP receive buffer, with a required minimum of 1 MiB, for
  bursts of image fragments. The operating system's `net.core.rmem_max` must
  permit the minimum. Linux reports twice the requested buffer size.

Verify the selection inside a newly opened container shell:

```bash
echo "$RMW_IMPLEMENTATION"  # rmw_cyclonedds_cpp
echo "$CYCLONEDDS_URI"     # /home/<user>/<workspace>/config/cyclonedds.xml
```

DDS reads its configuration when a process creates its participant. Restart
the ROS processes from new container shells after changing the XML or its
selection; existing processes and existing shell environments are unchanged.
An image rebuild is not needed to use the wrapper and XML changes.

## VectorNav

`vectornav.yaml` configures the serial device, 921600 baud, and 200 Hz IMU output
(`BO1.rateDivisor: 4` divides the sensor's 800 Hz base rate). The deployment starts
both driver nodes with this file through `vectornav.launch.py`:

```bash
ros2 launch /home/ros/memo_ws/config/vectornav.launch.py
```

Webviz monitors `/vectornav/imu_uncompensated` at an expected 200 Hz, with a
0.5-second stale timeout. Restart the VectorNav driver after changing its YAML
and restart `webviz websocket` after changing its health configuration.

`cyclonedds_spot.xml` and `cyclonedds_laptop.xml` are separate legacy peer
profiles. The wrapper does not select them by hostname. The legacy
`scripts/setup_unicast.sh` edits the invoking user's `.bashrc`, targets
`~/cotnav_ws/config`, and sets ROS domain 7; it is not the Thor container's
startup path.
