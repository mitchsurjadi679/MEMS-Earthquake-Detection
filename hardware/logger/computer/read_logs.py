#!/usr/bin/env python3
"""read_logs.py - load quakelog files on your computer for analysis and ML.

Usage from the command line (prints a summary, optionally plots):
    python read_logs.py path/to/quake_data
    python read_logs.py path/to/quake_data --plot

Usage from Python / Jupyter:
    from read_logs import load, to_windows
    df = load("quake_data")                    # one row per sample
    X, starts = to_windows(df, seconds=60)     # STEAD-shaped array: (n_windows, 6000, 3)

Needs: pandas, numpy (matplotlib only for --plot).
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

UNIX_EPOCH_JD = 2440587.5  # Julian Date of 1970-01-01 00:00 UTC


def load(data_dir):
    """Read every hourly file under data_dir into one DataFrame, sorted in time.

    Added columns:
      segment   increases by 1 wherever samples were dropped or the Arduino restarted;
                within a segment the samples are evenly spaced and unbroken
      t_unix    sample time, smoothed: a straight-line fit of Pi receive time against seq,
                which removes the few-millisecond USB jitter in pi_time_unix
      time_utc  t_unix as a pandas UTC timestamp
      jd        Julian Date (UTC), for lining up with your activity notes and with STEAD
      x_g, y_g, z_g   acceleration in g
      x_ms2, y_ms2, z_ms2   acceleration in m/s^2
    """
    # File names start with the UTC time they were opened, so name order is time order.
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv*"), recursive=True),
                   key=os.path.basename)
    if not files:
        raise FileNotFoundError(f"no .csv or .csv.gz files under {data_dir}")
    # Keep rows in the order they were written (receive times can jitter by a few ms).
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)

    scale = 0.0039
    info_path = os.path.join(data_dir, "station.json")
    if os.path.exists(info_path):
        with open(info_path) as f:
            scale = json.load(f).get("scale_g_per_count", scale)

    # A new segment starts wherever seq does not go up by exactly 1.
    df["segment"] = (df["seq"].diff() != 1).cumsum() - 1

    df["t_unix"] = df["pi_time_unix"].astype(float)
    for _, idx in df.groupby("segment").groups.items():
        if len(idx) < 2:
            continue
        seq = df.loc[idx, "seq"].to_numpy(float)
        t = df.loc[idx, "pi_time_unix"].to_numpy(float)
        slope, intercept = np.polyfit(seq - seq[0], t, 1)
        df.loc[idx, "t_unix"] = intercept + slope * (seq - seq[0])

    df["time_utc"] = pd.to_datetime(df["t_unix"], unit="s", utc=True)
    df["jd"] = df["t_unix"] / 86400.0 + UNIX_EPOCH_JD
    for axis in "xyz":
        df[f"{axis}_g"] = df[axis] * scale
        df[f"{axis}_ms2"] = df[f"{axis}_g"] * 9.80665  # same units as your earlier Adafruit-library recordings
    return df


def summary(df):
    """Per-segment start, end, length and measured sample rate."""
    rows = []
    for seg, g in df.groupby("segment"):
        dur = g["t_unix"].iloc[-1] - g["t_unix"].iloc[0]
        rows.append({
            "segment": seg,
            "start_utc": g["time_utc"].iloc[0],
            "end_utc": g["time_utc"].iloc[-1],
            "samples": len(g),
            "minutes": round(dur / 60, 2),
            "rate_hz": round((len(g) - 1) / dur, 3) if dur > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def to_windows(df, seconds=60, rate_hz=100, demean=True):
    """Cut unbroken stretches into fixed windows shaped like STEAD traces.

    STEAD stores 60 s at 100 Hz = 6000 samples x 3 channels (E, N, Z). Here channels are
    (x, y, z) in g, so mount the sensor with x pointing East, y North and z up to match.
    Note STEAD is mostly velocity from seismometers while this is acceleration, so compare
    features (e.g. frequency content, peaks relative to background) rather than raw values.

    Returns X with shape (n_windows, seconds*rate_hz, 3) and the UTC start time of each window.
    """
    n = int(seconds * rate_hz)
    windows, starts = [], []
    for _, g in df.groupby("segment"):
        a = g[["x_g", "y_g", "z_g"]].to_numpy()
        for i in range(len(a) // n):
            w = a[i * n:(i + 1) * n]
            if demean:
                w = w - w.mean(axis=0)  # remove gravity / tilt so only vibration remains
            windows.append(w)
            starts.append(g["time_utc"].iloc[i * n])
    X = np.stack(windows) if windows else np.empty((0, n, 3))
    return X, pd.Series(starts, name="window_start_utc")


def main():
    p = argparse.ArgumentParser(description="Summarise quakelog data")
    p.add_argument("data_dir")
    p.add_argument("--plot", action="store_true", help="plot the last 10 minutes")
    args = p.parse_args()

    df = load(args.data_dir)
    print(f"{len(df):,} samples from {df['time_utc'].iloc[0]} to {df['time_utc'].iloc[-1]}")
    print(summary(df).to_string(index=False))
    X, _ = to_windows(df)
    print(f"\n{len(X)} complete 60 s windows, array shape {X.shape}")
    print("\nStandard deviation (vibration level) in milli-g:")
    print((df[["x_g", "y_g", "z_g"]].std() * 1000).round(3).to_string())

    if args.plot:
        import matplotlib.pyplot as plt
        last = df[df["t_unix"] > df["t_unix"].iloc[-1] - 600]
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
        for ax, axis in zip(axes, "xyz"):
            ax.plot(last["time_utc"], last[f"{axis}_g"], lw=0.5)
            ax.set_ylabel(f"{axis} (g)")
        axes[-1].set_xlabel("UTC")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
