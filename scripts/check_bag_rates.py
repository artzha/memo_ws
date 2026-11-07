#!/usr/bin/env python3
"""Per-topic rate, gap and timestamp check for a rosbag2 (MCAP) bag. Run in the container."""
import argparse
import struct

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

DEFAULT_TOPICS = [
    "/camera/rgb/image_raw/compressed", "/camera/rgb/camera_info",
    "/camera/depth/image_raw", "/camera/depth/camera_info", "/kinect_imu",
    "/velodyne_packets", "/velodyne_points", "/scan",
    "/phone/gps", "/phone/gps_heading", "/phone/gps_with_heading",
    "/odometry", "/odometry/twist",
    "/vectornav/imu",
]


def has_header(msg_type):
    """True if the message's first field is a std_msgs/Header (its stamp is the first 8 CDR bytes)."""
    fields = get_message(msg_type).get_fields_and_field_types()
    return next(iter(fields.items()), (None, None)) == ("header", "std_msgs/Header")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bag", help="bag directory, e.g. /data/arthur/bags/mission_...")
    p.add_argument("--topics", nargs="+", default=DEFAULT_TOPICS,
                   help="topics to check (default: RGB-D, IMU, lidar, GPS, odometry)")
    p.add_argument("--gap-factor", type=float, default=1.5,
                   help="report gaps longer than this many median periods (default 1.5)")
    p.add_argument("--max-listed", type=int, default=10, help="gaps to list per topic")
    args = p.parse_args()

    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=args.bag, storage_id="mcap"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    topics = [t for t in args.topics if t in types]
    missing = [t for t in args.topics if t not in types]
    header = {t for t in topics if has_header(types[t])}
    navsat = {t for t in topics if types[t] == "sensor_msgs/msg/NavSatFix"}
    navsat_cls = get_message("sensor_msgs/msg/NavSatFix")

    r.set_filter(rosbag2_py.StorageFilter(topics=topics))
    recv = {t: [] for t in topics}
    stamp = {t: [] for t in topics}
    fixes = {t: [] for t in navsat}
    while r.has_next():
        t, data, ts = r.read_next()
        recv[t].append(ts * 1e-9)
        if t in header:
            sec, nsec = struct.unpack_from("<iI", data, 4)  # after the 4-byte CDR encapsulation
            stamp[t].append(sec + nsec * 1e-9)
        if t in navsat:
            m = deserialize_message(data, navsat_cls)
            fixes[t].append((m.latitude, m.longitude, m.status.status))

    t0 = min((v[0] for v in recv.values() if v), default=0.0)
    print(f"{'topic':36s} {'count':>7s} {'Hz':>8s} {'stamp Hz':>8s} {'max gap ms':>10s} "
          f"{'gaps':>5s} {'~missed':>7s} {'lag p50/max ms':>15s} {'non-mono':>8s}")
    notes = []
    for t in topics:
        a = np.array(recv[t])
        if len(a) < 2:
            print(f"{t:36s} {len(a):7d}  too few messages")
            continue
        hz = (len(a) - 1) / (a[-1] - a[0])
        # Gaps from header stamps when available (sensor timing), else receive times.
        s = np.array(stamp[t]) if t in header else a
        dt = np.diff(s)
        med = np.median(dt)
        big = np.where(dt > args.gap_factor * med)[0]
        missed = int(np.round(dt[big] / med).sum()) - len(big)
        line = f"{t:36s} {len(a):7d} {hz:8.2f} "
        if t in header:
            lag = (a - s) * 1e3
            line += f"{(len(s) - 1) / (s[-1] - s[0]):8.2f} "
        else:
            line += f"{'-':>8s} "
        line += f"{dt.max() * 1e3:10.1f} {len(big):5d} {missed:7d} "
        line += f"{np.median(lag):7.1f}/{lag.max():7.1f} " if t in header else f"{'-':>15s} "
        line += f"{int((dt <= 0).sum()):8d}"
        print(line)
        if len(big):
            listed = ", ".join(f"t+{a[i] - t0:.2f}s ({dt[i] * 1e3:.0f} ms)" for i in big[:args.max_listed])
            more = f" and {len(big) - args.max_listed} more" if len(big) > args.max_listed else ""
            notes.append(f"  {t}: gaps at {listed}{more}")

    for t in navsat:
        f = np.array(fixes[t])
        if len(f) < 2:
            continue
        changes = int(np.any(np.diff(f[:, :2], axis=0) != 0, axis=1).sum())
        span = recv[t][-1] - recv[t][0]
        vals, counts = np.unique(f[:, 2].astype(int), return_counts=True)
        status = {int(v): int(c) for v, c in zip(vals, counts)}
        notes.append(f"  {t}: {changes + 1} distinct positions ({changes / span:.2f} Hz of new fixes), "
                     f"status counts {status}")

    if notes:
        print("\nDetails (gaps use header stamps where the message has a header):")
        print("\n".join(notes))
    if missing:
        print("\nNot in bag:", " ".join(missing))


if __name__ == "__main__":
    main()
