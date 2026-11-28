#!/usr/bin/env python3
"""quakelog.py - read ADXL345 samples from the Arduino Uno or ESP32 over USB serial and save them to CSV.

Runs forever on the Raspberry Pi (as a systemd service, see install.sh).

Files: <data_dir>/<YYYY-MM-DD>/<station>_<YYYYMMDD>T<HHMMSS>Z.csv
  - a new file every UTC hour (named by the UTC time it was started; a restart mid-hour
    starts a new file rather than touching the old one)
  - when the hour ends the file is gzipped (.csv.gz, about 4x smaller)
  - columns: pi_time_unix, seq, x, y, z
      pi_time_unix  UTC time the Pi received the line (seconds since 1970, millisecond precision)
      seq           Arduino sample counter (resets to 0 when the Arduino restarts)
      x, y, z       raw counts, 1 count = 0.0039 g
Events (Arduino restarts, dropped samples, serial disconnects) go to <data_dir>/events.log.

Recovers on its own from: USB cable pulled, Arduino reset, Pi reboot or power cut
(a half-written hour is kept, and gzipped on the next start).
"""

import argparse
import glob
import gzip
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

import serial  # pyserial

SCALE_G_PER_COUNT = 0.0039
SAMPLE_RATE_HZ = 100
NO_DATA_TIMEOUT_S = 5      # reopen the port if nothing arrives for this long
STATS_EVERY_S = 60         # how often to print a health line to the journal
FLUSH_EVERY_S = 1          # how often to hand data to the OS (so quakewatch.py sees it live)
FSYNC_EVERY_S = 10         # how often to force data onto the SD card
MIN_FREE_GB = 1.0          # warn when the disk gets this full

log = logging.getLogger("quakelog")


def find_port(preferred):
    """Return the Arduino's serial device, or None if it isn't plugged in."""
    if preferred:
        # Windows ports (COM3) are not files, so only check existence elsewhere.
        return preferred if os.name == "nt" or os.path.exists(preferred) else None
    # /dev/serial/by-id names stay the same across reboots; fall back to ttyACM*/ttyUSB* (clones)
    for pattern in ("/dev/serial/by-id/*", "/dev/ttyACM*", "/dev/ttyUSB*"):
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
    # Not a Pi (testing on a Mac or Windows laptop): take the first USB serial port.
    from serial.tools import list_ports
    usb = [p.device for p in list_ports.comports() if p.vid is not None]
    return sorted(usb)[0] if usb else None


def clock_synced():
    """True if the Pi's clock has been set by NTP (the Pi has no battery clock of its own)."""
    try:
        out = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return out == "yes"
    except Exception:
        return None


def gzip_file(path):
    # Write to a temporary name first so a power cut never leaves a half-written .gz behind.
    tmp = path + ".gz.tmp"
    with open(path, "rb") as src, gzip.open(tmp, "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst)
    os.replace(tmp, path + ".gz")
    os.remove(path)


def gzip_in_background(path):
    """Compress a finished hour without pausing logging (slow on a Pi Zero, ~10+ s)."""
    def work():
        try:
            gzip_file(path)
        except Exception as e:
            log.warning("could not compress %s: %s", path, e)
    threading.Thread(target=work, daemon=True).start()


class HourlyWriter:
    """Writes rows to one CSV per UTC hour and gzips each file once its hour is over."""

    def __init__(self, data_dir, station):
        self.data_dir = data_dir
        self.station = station
        self.hour_key = None
        self.path = None
        self.f = None
        self.last_flush = self.last_fsync = time.monotonic()
        self.compress_leftovers()

    def compress_leftovers(self):
        # Plain .csv files from before a crash or reboot: their hour is over, so gzip them.
        for tmp in glob.glob(os.path.join(self.data_dir, "*", "*.gz.tmp")):
            os.remove(tmp)  # compression interrupted by a power cut; the .csv is still there
        for path in glob.glob(os.path.join(self.data_dir, "*", "*.csv")):
            try:
                gzip_file(path)
                log.info("compressed leftover %s", path)
            except Exception as e:
                log.warning("could not compress %s: %s", path, e)

    def open_for(self, t):
        dt = datetime.fromtimestamp(t, tz=timezone.utc)
        key = dt.strftime("%Y%m%dT%H")
        if key == self.hour_key:
            return
        self.close(compress=True)
        day_dir = os.path.join(self.data_dir, dt.strftime("%Y-%m-%d"))
        os.makedirs(day_dir, exist_ok=True)
        self.path = os.path.join(day_dir, f"{self.station}_{dt.strftime('%Y%m%dT%H%M%S')}Z.csv")
        self.f = open(self.path, "w", buffering=1 << 16)
        self.f.write("pi_time_unix,seq,x,y,z\n")
        self.hour_key = key
        log.info("writing %s", self.path)

    def write(self, t, seq, x, y, z):
        self.open_for(t)
        self.f.write(f"{t:.3f},{seq},{x},{y},{z}\n")
        now = time.monotonic()
        if now - self.last_flush >= FLUSH_EVERY_S:
            self.f.flush()
            self.last_flush = now
        if now - self.last_fsync >= FSYNC_EVERY_S:
            os.fsync(self.f.fileno())
            self.last_fsync = now

    def close(self, compress=False):
        if self.f:
            self.f.flush()
            os.fsync(self.f.fileno())
            self.f.close()
            self.f = None
            if compress:
                gzip_in_background(self.path)
        self.hour_key = None


class EventLog:
    """Human-readable log of anything unusual, kept next to the data."""

    def __init__(self, data_dir):
        self.path = os.path.join(data_dir, "events.log")

    def __call__(self, msg):
        line = f"{datetime.now(timezone.utc).isoformat(timespec='milliseconds')} {msg}"
        log.warning(msg)
        with open(self.path, "a") as f:
            f.write(line + "\n")


def write_station_info(data_dir, station):
    info = {
        "station": station,
        "sensor": "ADXL345 via Arduino Uno or ESP32",
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "range_g": 16,
        "scale_g_per_count": SCALE_G_PER_COUNT,
        "columns": ["pi_time_unix", "seq", "x", "y", "z"],
        "time": "pi_time_unix is UTC seconds since 1970-01-01 when the Pi received the sample",
    }
    with open(os.path.join(data_dir, "station.json"), "w") as f:
        json.dump(info, f, indent=2)


def run(args):
    os.makedirs(args.data_dir, exist_ok=True)
    write_station_info(args.data_dir, args.station)
    event = EventLog(args.data_dir)
    writer = HourlyWriter(args.data_dir, args.station)

    # systemd stops the service with SIGTERM; turn it into a normal exit so the file is flushed.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    try:
        loop(args, event, writer)
    finally:
        writer.close(compress=False)  # gzipped on the next start
        event("logger stopped")


def loop(args, event, writer):
    synced = clock_synced()
    event(f"logger started, station={args.station}, clock_synced={synced}")
    if synced is False:
        event("Pi clock not NTP-synced yet; timestamps may be wrong until it connects to the internet")

    last_seq = None
    stats = {"rows": 0, "gaps": 0, "lost": 0, "bad": 0}
    last_stats = time.monotonic()
    waiting_logged = False

    while True:
        port = find_port(args.port)
        if port is None:
            if not waiting_logged:
                event("no Arduino found on USB, waiting")
                waiting_logged = True
            time.sleep(2)
            continue
        waiting_logged = False

        try:
            # Opening the port resets the board, so the first lines are its startup header.
            # DTR/RTS are released first: on many ESP32 boards these lines drive the reset and
            # boot pins, and leaving them asserted can hold the ESP32 in reset.
            ser = serial.Serial()
            ser.port, ser.baudrate, ser.timeout = port, args.baud, 1
            ser.dtr = False
            ser.rts = False
            ser.open()
            with ser:
                event(f"serial opened {port}")
                last_data = time.monotonic()
                while True:
                    raw = ser.readline()
                    t = time.time()
                    now = time.monotonic()

                    if now - last_stats >= STATS_EVERY_S:
                        rate = stats["rows"] / (now - last_stats)
                        log.info("rate=%.1f Hz rows=%d gaps=%d lost_samples=%d bad_lines=%d file=%s",
                                 rate, stats["rows"], stats["gaps"], stats["lost"], stats["bad"],
                                 writer.path)
                        free_gb = shutil.disk_usage(args.data_dir).free / 1e9
                        if free_gb < MIN_FREE_GB:
                            event(f"WARNING low disk space: {free_gb:.2f} GB free")
                        stats = dict.fromkeys(stats, 0)
                        last_stats = now

                    if not raw:
                        if now - last_data > NO_DATA_TIMEOUT_S:
                            event(f"no data for {NO_DATA_TIMEOUT_S}s, reopening serial port")
                            break
                        continue

                    line = raw.decode("ascii", errors="replace").strip()
                    if not line:
                        continue
                    if line.startswith("#"):
                        # Status line from the Arduino (startup header, errors, warnings).
                        event(f"arduino: {line[1:].strip()}")
                        if line.startswith("#QUAKELOG"):
                            last_seq = None  # counter restarted
                        continue

                    parts = line.split(",")
                    try:
                        seq, x, y, z = (int(p) for p in parts)
                    except ValueError:
                        stats["bad"] += 1  # half a line, usually right after the port opens
                        continue

                    if last_seq is not None and seq != last_seq + 1:
                        if seq > last_seq:
                            stats["gaps"] += 1
                            stats["lost"] += seq - last_seq - 1
                            event(f"gap: {seq - last_seq - 1} samples missing after seq {last_seq}")
                        else:
                            event(f"seq went from {last_seq} to {seq} (Arduino restarted)")
                    last_seq = seq
                    last_data = now

                    writer.write(t, seq, x, y, z)
                    stats["rows"] += 1

        except (serial.SerialException, OSError) as e:
            event(f"serial error: {e}; retrying")
            time.sleep(2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--station", default="STA01", help="short name for this sensor, used in file names")
    p.add_argument("--data-dir", default=os.path.expanduser("~/quake_data"))
    p.add_argument("--port", default=None, help="serial device; default is to auto-detect")
    p.add_argument("--baud", type=int, default=115200)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run(args)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
