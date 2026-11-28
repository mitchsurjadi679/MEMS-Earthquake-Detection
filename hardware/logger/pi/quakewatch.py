#!/usr/bin/env python3
"""quakewatch.py - live check that quakelog is collecting data, without interrupting it.

The logger owns the serial port, so this never touches the Arduino. It reads the newest
lines of the file the logger is writing and shows, refreshed every second:
  - overall status: OK / WARNING / NOT LOGGING, with the reason
  - seconds since the last sample, sample rate and missing samples over the last 10 s
  - the latest x, y, z reading in g, and the noise level (standard deviation) per axis
  - a 10-second bar graph of vibration, so you can see a stomp or a door slam appear
  - the last few lines of events.log (restarts, disconnects, gaps)

Run on the Pi (or over SSH from your computer):
    python3 quakewatch.py                 # live screen, Ctrl+C to quit
    python3 quakewatch.py --once          # print one status report and exit
Exit code with --once: 0 = OK, 1 = warning, 2 = not logging.
"""

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

WINDOW_S = 10          # how much recent data the statistics cover
TAIL_BYTES = 96_000    # enough for well over 10 s of rows at 100 Hz
BARS = " ▁▂▃▄▅▆▇█"

GREEN, YELLOW, RED, DIM, BOLD, RESET = "\033[32m", "\033[33m", "\033[31m", "\033[2m", "\033[1m", "\033[0m"


def newest_data_file(data_dir):
    """The file the logger is writing now: the newest plain .csv (finished hours are .csv.gz)."""
    files = glob.glob(os.path.join(data_dir, "*", "*.csv"))
    return max(files, key=os.path.getmtime) if files else None


def read_tail(path):
    """Parse the last rows of a CSV: list of (pi_time, seq, x, y, z)."""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - TAIL_BYTES))
        chunk = f.read().decode("ascii", errors="replace")
    rows = []
    for line in chunk.splitlines()[1:]:  # first line may be cut in half (or is the header)
        parts = line.split(",")
        if len(parts) != 5:
            continue
        try:
            rows.append((float(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])))
        except ValueError:
            continue
    return rows


def service_state():
    try:
        return subprocess.run(["systemctl", "is-active", "quakelog"],
                              capture_output=True, text=True, timeout=3).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def last_events(data_dir, n):
    path = os.path.join(data_dir, "events.log")
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 4000))
        lines = f.read().decode("utf-8", errors="replace").splitlines()
    return lines[-n:]


def std(values):
    if len(values) < 2:
        return 0.0
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def check(data_dir, scale, rate_hz):
    """Collect everything the screen shows. Returns a dict."""
    now = time.time()
    r = {"now": now, "service": service_state(), "file": newest_data_file(data_dir),
         "rows": [], "problems": [], "level": 0}
    r["free_gb"] = shutil.disk_usage(data_dir).free / 1e9 if os.path.isdir(data_dir) else None

    if r["file"]:
        rows = read_tail(r["file"])
        r["rows"] = [row for row in rows if row[0] >= rows[-1][0] - WINDOW_S] if rows else []

    rows = r["rows"]
    if r["service"] not in ("active", "unknown"):
        r["problems"].append((2, f"logger service is {r['service']} (start it: sudo systemctl start quakelog)"))
    if not rows:
        r["problems"].append((2, f"no data found under {data_dir}"))
    else:
        r["age"] = now - rows[-1][0]
        span = rows[-1][0] - rows[0][0]
        r["rate"] = (len(rows) - 1) / span if span > 0 else 0.0
        r["missing"] = sum(max(0, b[1] - a[1] - 1) for a, b in zip(rows, rows[1:]))
        r["latest_g"] = [v * scale for v in rows[-1][2:]]
        r["std_mg"] = [std([row[i] for row in rows]) * scale * 1000 for i in (2, 3, 4)]

        # Vibration bar graph: one bar per 0.5 s, height = shaking (std of x, y, z combined).
        bars = []
        t_end = rows[-1][0]
        for k in range(int(WINDOW_S * 2)):
            lo, hi = t_end - WINDOW_S + k * 0.5, t_end - WINDOW_S + (k + 1) * 0.5
            chunk = [row for row in rows if lo < row[0] <= hi]
            bars.append(math.sqrt(sum(std([row[i] for row in chunk]) ** 2 for i in (2, 3, 4))) * scale * 1000
                        if len(chunk) > 1 else None)
        r["bars"] = bars

        if r["age"] > 5:
            r["problems"].append((2, f"no new samples for {r['age']:.0f} s (check USB cable / events below)"))
        if span >= WINDOW_S * 0.8 and r["rate"] < rate_hz * 0.95:
            r["problems"].append((1, f"sample rate {r['rate']:.1f} Hz is below {rate_hz} Hz"))
        if r["missing"]:
            r["problems"].append((1, f"{r['missing']} samples missing in the last {WINDOW_S} s"))
        if abs(math.sqrt(sum(g * g for g in r["latest_g"])) - 1.0) > 0.3:
            r["problems"].append((1, "total acceleration is far from 1 g: sensor moving, loose, or misread"))
    if r["free_gb"] is not None and r["free_gb"] < 1.0:
        r["problems"].append((1, f"low disk space: {r['free_gb']:.2f} GB free"))

    r["level"] = max((lvl for lvl, _ in r["problems"]), default=0)
    return r


def render(r, data_dir, color=True):
    c = (lambda code: code) if color else (lambda code: "")
    label = {0: (GREEN, "OK - collecting"), 1: (YELLOW, "WARNING"), 2: (RED, "NOT LOGGING")}[r["level"]]
    out = []
    utc = datetime.fromtimestamp(r["now"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    out.append(f"{c(BOLD)}quakewatch{c(RESET)}  {utc}   status: {c(label[0])}{c(BOLD)}{label[1]}{c(RESET)}")
    for _, msg in r["problems"]:
        out.append(f"  {c(YELLOW)}! {msg}{c(RESET)}")
    out.append("")
    out.append(f"service    {r['service']}")
    out.append(f"file       {os.path.relpath(r['file'], data_dir) if r['file'] else '-'}")
    if r["free_gb"] is not None:
        out.append(f"disk free  {r['free_gb']:.1f} GB  (about {r['free_gb'] / 0.065:.0f} days of data left)")
    if r["rows"]:
        out.append(f"last data  {r['age']:.1f} s ago    rate {r['rate']:.1f} Hz    "
                   f"missing {r['missing']} in last {WINDOW_S} s")
        x, y, z = r["latest_g"]
        out.append(f"latest     x {x:+.3f} g   y {y:+.3f} g   z {z:+.3f} g")
        sx, sy, sz = r["std_mg"]
        out.append(f"noise      x {sx:.1f} mg   y {sy:.1f} mg   z {sz:.1f} mg   (std over {WINDOW_S} s)")
        known = [b for b in r["bars"] if b is not None]
        top = max(max(known, default=0), 20.0)  # fixed floor so normal noise stays low on the graph
        graph = "".join(" " if b is None else BARS[min(len(BARS) - 1, int(b / top * (len(BARS) - 1) + 0.5))]
                        for b in r["bars"])
        out.append(f"vibration  |{graph}|  last {WINDOW_S} s, top of scale = {top:.0f} mg")
    out.append("")
    out.append(f"{c(DIM)}recent events (events.log):{c(RESET)}")
    for line in last_events(data_dir, 5) or ["  (none)"]:
        out.append(f"  {line}")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=os.path.expanduser("~/quake_data"))
    p.add_argument("--once", action="store_true", help="print one report and exit")
    args = p.parse_args()

    scale, rate_hz = 0.0039, 100
    info = os.path.join(args.data_dir, "station.json")
    if os.path.exists(info):
        with open(info) as f:
            meta = json.load(f)
        scale, rate_hz = meta.get("scale_g_per_count", scale), meta.get("sample_rate_hz", rate_hz)

    if args.once:
        r = check(args.data_dir, scale, rate_hz)
        print(render(r, args.data_dir, color=sys.stdout.isatty()))
        sys.exit(r["level"])

    try:
        while True:
            r = check(args.data_dir, scale, rate_hz)
            sys.stdout.write("\033[H\033[2J" + render(r, args.data_dir) + "\n\nCtrl+C to quit")
            sys.stdout.flush()
            time.sleep(1)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
