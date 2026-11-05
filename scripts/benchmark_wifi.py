#!/usr/bin/env python3
"""Plot the router vs Thor Wi-Fi link comparison over time.

Reads the CSV written by data/network/link_compare/link_compare.py (one ping per
second on each path) and plots, per time window: packet loss, median latency with
its 5th-95th percentile band, worst-case latency, and Wi-Fi RSSI for both paths.

    python3 scripts/benchmark_wifi.py
    python3 scripts/benchmark_wifi.py --window 30 --out wifi.png
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

DEFAULT_CSV = "data/network/link_compare/link_compare.csv"

# (column prefix, legend label, color). Blue and red from the paper-figure palette
# (blue #5383ec, yellow #f1bf42, red #d85140, green #58a65c, purple #9648eb); yellow
# is skipped because it's too faint on white for lines.
PATHS = [
    ("router", "GL.iNet router (wired)", "#5383ec"),
    ("wifi", "Thor Wi-Fi card", "#d85140"),
]
TEXT = "#262626"
FRAME = "#bdbdbd"
GRID_MAJOR = "#dcdcdc"
GRID_MINOR = "#ececec"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.facecolor": "white",
    "axes.edgecolor": FRAME,
    "axes.linewidth": 1.0,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def tint(color: str, amount: float = 0.55) -> tuple:
    """Blend a color toward white, for marker faces and legend swatches."""
    rgb = mcolors.to_rgb(color)
    return tuple(c + (1 - c) * amount for c in rgb)


def window_stats(df: pd.DataFrame, prefix: str, window: str) -> pd.DataFrame:
    """Loss % over all pings, latency percentiles over the pings that got a reply."""
    grouped = df.resample(window)
    ms = df[f"{prefix}_ms"]
    return pd.DataFrame({
        "loss_pct": 100 * (1 - grouped[f"{prefix}_ok"].mean()),
        "p05": ms.resample(window).quantile(0.05),
        "median": ms.resample(window).median(),
        "p95": ms.resample(window).quantile(0.95),
        "max": ms.resample(window).max(),
    })


def plot_series(ax, x, y, color: str, band=None) -> None:
    """Line with light-filled circle markers and an optional same-hue band."""
    if band is not None:
        ax.fill_between(x, band[0], band[1], color=color, alpha=0.18, linewidth=0)
    ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=6,
            markerfacecolor=tint(color), markeredgecolor=color, markeredgewidth=1.5)


def style_axis(ax, title: str, ylabel: str, note: str) -> None:
    ax.set_title(title, fontsize=14, fontweight="bold", color=TEXT, pad=8)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.minorticks_on()
    ax.grid(which="major", color=GRID_MAJOR, linewidth=0.9)
    ax.grid(which="minor", color=GRID_MINOR, linewidth=0.7, linestyle="--")
    ax.set_axisbelow(True)
    ax.tick_params(which="minor", length=0)
    ax.text(0.02, 0.95, note, transform=ax.transAxes, ha="left", va="top",
            fontsize=10.5, fontweight="bold", color="#404040",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": 0.85})


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot router vs Thor Wi-Fi link quality.")
    parser.add_argument("--csv", default=DEFAULT_CSV, help=f"Input CSV (default: {DEFAULT_CSV}).")
    parser.add_argument("--window", type=int, default=60, help="Window size in seconds (default: 60).")
    parser.add_argument("--out", help="Output PNG (default: next to the CSV).")
    args = parser.parse_args()

    df = pd.read_csv(args.csv, parse_dates=["iso_time"]).set_index("iso_time")
    window = f"{args.window}s"
    stats = {prefix: window_stats(df, prefix, window) for prefix, _, _ in PATHS}

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), sharex=True, facecolor="white")
    (ax_loss, ax_lat), (ax_max, ax_rssi) = axes

    for prefix, _, color in PATHS:
        s = stats[prefix]
        plot_series(ax_loss, s.index, s["loss_pct"], color)
        plot_series(ax_lat, s.index, s["median"], color, band=(s["p05"], s["p95"]))
        plot_series(ax_max, s.index, s["max"], color)

    style_axis(ax_loss, "Packet Loss", "Packet loss (%)", "Lower is Better")
    # Headroom so the corner note doesn't cover the highest point.
    ax_loss.set_ylim(0, max(1.0, ax_loss.get_ylim()[1]) * 1.2)

    # Latency spans ~5 ms to ~1 s, so both latency panels use a log scale.
    style_axis(ax_lat, "Median Latency (5th–95th percentile band)", "Latency (ms)", "Lower is Better")
    ax_lat.set_yscale("log")
    style_axis(ax_max, "Worst-Case Latency", "Latency (ms)", "Lower is Better")
    ax_max.set_yscale("log")
    # Headroom so the corner note doesn't cover the highest points.
    for ax in (ax_lat, ax_max):
        low, high = ax.get_ylim()
        ax.set_ylim(low, high * 4)

    # Router RSSI is its repeater link to utexas-iot, read over SSH by the logger.
    style_axis(ax_rssi, "Wi-Fi Signal (RSSI, min–max band)", "RSSI (dBm)", "Higher is Better")
    starts = []
    for prefix, _, color in PATHS:
        col = f"{prefix}_rssi_dbm"
        rssi = df[col].dropna() if col in df else pd.Series(dtype=float)
        if rssi.empty:
            continue
        r = rssi.resample(window)
        plot_series(ax_rssi, r.median().index, r.median(), color, band=(r.min(), r.max()))
        if rssi.index[0] > df.index[0] + pd.Timedelta(window):
            starts.append(f"{dict((p, l) for p, l, _ in PATHS)[prefix].split(' (')[0]} from {rssi.index[0]:%H:%M}")
    if not ax_rssi.lines:
        ax_rssi.text(0.5, 0.5, "No RSSI recorded in this range", transform=ax_rssi.transAxes,
                     ha="center", va="center", color=TEXT)
    elif starts:
        ax_rssi.text(0.02, 0.05, "RSSI logged: " + ", ".join(starts), transform=ax_rssi.transAxes,
                     ha="left", va="bottom", fontsize=9.5, color="#595959")

    for ax in (ax_max, ax_rssi):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_xlabel("Time", fontsize=11)
    for ax in axes.flat:
        ax.tick_params(axis="x", labelbottom=True)

    start, end = df.index[0], df.index[-1]
    fig.suptitle(
        f"Router vs Thor Wi-Fi  ·  {start:%Y-%m-%d %H:%M}–{end:%H:%M}, "
        f"{args.window} s windows, 1 ping/s to 8.8.8.8",
        fontsize=12, color="#595959", y=0.995,
    )
    swatches = [Patch(facecolor=tint(c), edgecolor=c, linewidth=1.8, label=label) for _, label, c in PATHS]
    fig.legend(handles=swatches, loc="lower center", ncol=len(PATHS), frameon=False,
               prop={"weight": "bold", "size": 12}, handlelength=1.6, handleheight=1.1,
               columnspacing=2.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 0.97), h_pad=2.0, w_pad=2.5)

    out = args.out or os.path.join(os.path.dirname(args.csv), "link_compare.png")
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"Wrote {out}")

    print(f"\n{len(df)} samples, {start:%H:%M:%S}–{end:%H:%M:%S}")
    for prefix, label, _ in PATHS:
        ms = df[f"{prefix}_ms"].dropna()
        print(f"  {label:24s} loss {100 * (1 - df[f'{prefix}_ok'].mean()):.2f}%  "
              f"median {ms.median():.1f} ms  p95 {ms.quantile(0.95):.1f} ms  max {ms.max():.0f} ms")
    for prefix, label, _ in PATHS:
        col = f"{prefix}_rssi_dbm"
        if col in df and df[col].notna().any():
            rssi = df[col].dropna()
            print(f"  {label + ' RSSI':30s} median {rssi.median():.0f} dBm  min {rssi.min():.0f}  max {rssi.max():.0f}  "
                  f"({len(rssi)} samples from {rssi.index[0]:%H:%M:%S})")
    if "router_freq_mhz" in df and df["router_freq_mhz"].notna().any():
        bands = df["router_freq_mhz"].dropna().map(lambda f: "2.4 GHz" if f < 3000 else "5 GHz").value_counts()
        print("  Router repeater band: " + ", ".join(f"{b} ({n} samples)" for b, n in bands.items()))

if __name__ == "__main__":
    main()
