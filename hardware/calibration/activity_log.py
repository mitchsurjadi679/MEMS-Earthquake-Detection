#!/usr/bin/env python3
"""activity_log.py - write down what you are doing during a trial run, with exact times.

Run it on the SAME computer that runs quakelog.py (your Mac now, the Pi later), in a second
terminal window, so both use the same clock and the times line up with the sensor data.

Two ways to use it:

  Free mode (you type what happens, when it happens):
      python3 activity_log.py
      > jump                 an instant event, timed when you press Enter
      > +walking             start of something that lasts
      > -                    end of the last thing you started (or "-walking")
      > 1                    a preset (shortcut) - the list is shown when it starts
      > q                    quit

  Guided mode (it tells you what to do and logs the times itself - more accurate):
      python3 activity_log.py --guided                   the built-in ~8 minute trial
      python3 activity_log.py --guided my_protocol.txt   your own steps (format below)

Output: ~/quake_activity/activity_<UTC start>.csv with columns
    t_unix   UTC seconds since 1970 (same clock and units as quakelog's pi_time_unix)
    jd       Julian Date (UTC) of that moment
    t_rel_s  seconds since this activity log started
    kind     info | mark | start | end
    label    what happened
Each line is saved to disk as soon as you press Enter, so nothing is lost if you close the window.

Protocol file format (one step per line, '#' starts a comment):
    span, 60, quiet baseline - stand still, don't touch the table
    mark, 3, jump next to the sensor
  'span, N, label' logs a start, counts down N seconds, logs an end.
  'mark, N, label' counts 3-2-1, logs the instant you are told to act, then waits N seconds.

Needs only Python 3 (no extra packages).
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime, timezone

UNIX_EPOCH_JD = 2440587.5  # Julian Date of 1970-01-01 00:00 UTC (same constant as read_logs.py)

DEFAULT_PRESETS = [
    "jump next to sensor",
    "stomp next to sensor",
    "tap table / sensor mount",
    "door closed",
    "drop object on floor",
    "chair moved",
    "car or truck passing outside",
    "someone walks past",
]

# The built-in guided trial. Quiet spans between actions give the analysis a clean
# before/after for each event, and the repeated jumps let it measure your reaction delay.
DEFAULT_PROTOCOL = """
span, 60, quiet baseline - stand still, don't touch anything
mark, 10, sync tap - tap the table next to the sensor once, sharply
mark, 10, sync tap - tap the table next to the sensor once, sharply
mark, 10, sync tap - tap the table next to the sensor once, sharply
span, 30, quiet
span, 30, typing on a keyboard on the same table
span, 20, quiet
span, 30, walking around the room
span, 20, quiet
mark, 10, jump next to the sensor
mark, 10, jump next to the sensor
mark, 10, jump next to the sensor
span, 20, quiet
mark, 10, stomp 1 m from the sensor
mark, 10, stomp 3 m from the sensor
span, 20, quiet
mark, 10, close a door firmly
mark, 10, drop a book on the floor from waist height
span, 20, quiet
span, 30, someone else walks past (or move a chair around)
span, 60, quiet baseline (end)
"""


def now():
    t = time.time()
    return t, t / 86400.0 + UNIX_EPOCH_JD


class ActivityLog:
    def __init__(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.t0, self.jd0 = now()
        stamp = datetime.fromtimestamp(self.t0, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = os.path.join(out_dir, f"activity_{stamp}.csv")
        self.f = open(self.path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t_unix", "jd", "t_rel_s", "kind", "label"])
        self.open_spans = []  # labels started with + and not yet ended
        self.write("info", "activity log started", t=self.t0)

    def write(self, kind, label, t=None):
        if t is None:
            t, _ = now()
        jd = t / 86400.0 + UNIX_EPOCH_JD
        rel = t - self.t0
        self.w.writerow([f"{t:.3f}", f"{jd:.8f}", f"{rel:.3f}", kind, label])
        self.f.flush()
        os.fsync(self.f.fileno())
        sym = {"mark": "*", "start": "+", "end": "-", "info": "i"}[kind]
        print(f"  [{rel:8.2f} s | JD {jd:.6f}]  {sym} {label}")
        return t

    def close(self):
        for label in reversed(self.open_spans):
            self.write("end", label + " (auto-closed at quit)")
        self.write("info", "activity log stopped")
        self.f.close()


def free_mode(log, presets):
    print("\nType what you're doing and press Enter. The time is taken when you press Enter.")
    print("  text = instant event   +text = start   - or -text = end   ? = help   q = quit")
    print("Presets:")
    for i, p in enumerate(presets, 1):
        print(f"  {i} = {p}")
    print()
    while True:
        try:
            line = input("> ")
        except EOFError:
            break
        t, _ = now()  # time of the Enter key, before any processing
        line = line.strip()
        if not line:
            continue
        if line.lower() in ("q", "quit", "exit"):
            break
        if line == "?":
            print("  text = instant event   +text = start   - or -text = end   q = quit")
            for i, p in enumerate(presets, 1):
                print(f"  {i} = {p}")
            continue
        if line.isdigit() and 1 <= int(line) <= len(presets):
            log.write("mark", presets[int(line) - 1], t=t)
        elif line.startswith("+"):
            label = line[1:].strip() or "activity"
            log.open_spans.append(label)
            log.write("start", label, t=t)
        elif line.startswith("-"):
            label = line[1:].strip()
            if not label:
                if not log.open_spans:
                    print("  (nothing to end - start something with +label first)")
                    continue
                label = log.open_spans.pop()
            elif label in log.open_spans:
                log.open_spans.remove(label)
            log.write("end", label, t=t)
        else:
            log.write("mark", line, t=t)


def parse_protocol(text):
    steps = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",", 2)]
        if len(parts) != 3 or parts[0] not in ("span", "mark"):
            sys.exit(f"protocol line {n} not understood: {raw!r}\n"
                     "expected 'span, seconds, label' or 'mark, seconds, label'")
        steps.append((parts[0], float(parts[1]), parts[2]))
    return steps


def countdown(seconds, prefix):
    end = time.monotonic() + seconds
    while True:
        left = end - time.monotonic()
        if left <= 0:
            break
        print(f"\r    {prefix} {left:5.1f} s left ", end="", flush=True)
        time.sleep(min(0.1, left))
    print("\r" + " " * 60 + "\r", end="")


def guided_mode(log, steps):
    total = sum(s for _, s, _ in steps) + 3 * sum(1 for k, _, _ in steps if k == "mark")
    print(f"\nGuided trial: {len(steps)} steps, about {total / 60:.1f} minutes.")
    print("Make sure quakelog.py is already running. Press Enter to begin (Ctrl+C stops early).")
    input()
    for i, (kind, secs, label) in enumerate(steps, 1):
        print(f"\nStep {i}/{len(steps)}: {label}")
        if kind == "span":
            log.open_spans.append(label)
            log.write("start", label)
            countdown(secs, "keep going...")
            log.open_spans.remove(label)
            log.write("end", label)
        else:
            for c in ("3", "2", "1"):
                print(f"    {c}...", flush=True)
                time.sleep(1)
            print("\a    >>> NOW <<<", flush=True)  # \a beeps in most terminals
            log.write("mark", label)
            countdown(secs, "hold still...")
    print("\nTrial finished.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=os.path.expanduser("~/quake_activity"),
                   help="where to save the activity CSV (keep it OUT of the quake_data folder)")
    p.add_argument("--guided", nargs="?", const="default", metavar="PROTOCOL_FILE",
                   help="run a guided trial; give a protocol file or leave empty for the built-in one")
    p.add_argument("--presets", help="comma-separated shortcut labels for free mode")
    args = p.parse_args()

    log = ActivityLog(args.out_dir)
    print(f"Saving to {log.path}")
    print(f"t = 0 is now: {datetime.fromtimestamp(log.t0, tz=timezone.utc):%Y-%m-%d %H:%M:%S} UTC"
          f" = JD {log.jd0:.6f}")
    try:
        if args.guided:
            text = DEFAULT_PROTOCOL if args.guided == "default" else open(args.guided).read()
            guided_mode(log, parse_protocol(text))
        else:
            presets = [s.strip() for s in args.presets.split(",")] if args.presets else DEFAULT_PRESETS
            free_mode(log, presets)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        log.close()
        print(f"Saved {log.path}")


if __name__ == "__main__":
    main()
