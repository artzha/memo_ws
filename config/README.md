# Deployment restart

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
