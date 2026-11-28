#!/usr/bin/env python3
"""build_colab_notebook.py - assemble calibration_colab.ipynb from the source files.

The notebook carries its own copies of read_logs.py, calibrate.py and colab_recorder.py
(as %%writefile cells), so in Colab nothing needs uploading. Re-run this script after
changing any of those files:

    python3 build_colab_notebook.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = {
    "read_logs.py": os.path.join(HERE, "..", "logger", "computer", "read_logs.py"),
    "calibrate.py": os.path.join(HERE, "calibrate.py"),
    "colab_recorder.py": os.path.join(HERE, "colab_recorder.py"),
}
OUT = os.path.join(HERE, "calibration_colab.ipynb")

sys.path.insert(0, HERE)
from activity_log import DEFAULT_PROTOCOL  # same guided trial as the Terminal version



def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text, hidden=False):
    meta = {"cellView": "form"} if hidden else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def writefile(name):
    with open(SOURCES[name]) as f:
        body = f.read()
    return code(f"%%writefile {name}\n{body}")


cells = [
    md("""
# Earthquake sensor trial: record, line up in time, and see what causes what

This notebook does the whole trial in Colab:

1. **Record.** Reads the ADXL345 through the Arduino's USB cable, straight from your browser, and logs
   what you're doing (buttons, or a guided trial that tells you what to do).
2. **Time scale.** Puts the recording on a Julian Date time scale with t = 0 at the first sample.
3. **Analyse.** Plots the run with your activities on it and measures each one's effect: how big it is,
   which axis, what frequency, and whether a simple earthquake trigger would have fired (a false positive).

**You need:** Chrome or Edge on a computer (Safari and Firefox can't open USB ports from a web page),
and the Arduino already flashed with `quakelog_adxl345.ino` (one time, in the Arduino IDE). Close the Arduino
IDE's Serial Monitor first. Only one program can use the USB port at a time.

Sensor and activity times both come from your computer's clock, so they line up exactly.
Long unattended recordings (days or weeks) still belong on the Raspberry Pi with `quakelog.py`.
Part 2 loads those files here for analysis.
"""),
    md("""
## Setup (run every time you open the notebook)
The next three cells write the helper code to the Colab runtime. Run them. You don't need to edit them,
but they are readable if you want to see how it works.
"""),
    writefile("read_logs.py"),
    writefile("calibrate.py"),
    writefile("colab_recorder.py"),
    code("""
#@title Settings
SAVE_TO_DRIVE = True  #@param {type:"boolean"}
STATION = "TRIAL"  #@param {type:"string"}
#@markdown With SAVE_TO_DRIVE on, recordings go to *My Drive/quake_trials* and survive the
#@markdown Colab runtime resetting. Off = saved on the runtime only (download before closing).

import os, glob, importlib, shutil
from datetime import datetime, timezone
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    DATA_ROOT = "/content/drive/MyDrive/quake_trials"
else:
    DATA_ROOT = "/content/quake_trials"
os.makedirs(DATA_ROOT, exist_ok=True)

def new_trial_dir(prefix="trial"):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(DATA_ROOT, f"{prefix}_{stamp}")
    os.makedirs(path)
    return path

def list_trials():
    return sorted(d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d)))

print("Saving trials in", DATA_ROOT)
print("Trials so far:", list_trials() or "none")
""", hidden=True),
    md("""
## Part 1. Record a trial

Run the cell below and a recorder panel appears.

1. Click **Connect Arduino (USB)** and pick the Arduino in the pop-up. On a Mac it's usually called
   *usbmodem…* or *USB Serial*. The rate should settle at about 100 Hz. Stomp next to the sensor and a
   spike should appear in the vibration strip.
2. Either click **Run guided trial**, which tells you what to do and logs the times itself (about 10 minutes;
   the steps are in `PROTOCOL` below and you can edit them), or log things yourself with the buttons:
   - a preset button or **Mark now** logs an instant (the time is taken when you click),
   - **Start** logs something that lasts, and its **End** button closes it.
3. Click **Stop and save** when you're done, then go to Part 3.

Don't re-run this cell or run other cells while recording. Re-running it closes the panel, and other
cells make saving wait.
"""),
    code(f'''
PROTOCOL = """
{DEFAULT_PROTOCOL.strip()}
"""
PRESETS = ["jump next to sensor", "stomp next to sensor", "tap table", "door closed",
           "drop object", "chair moved", "car or truck outside", "someone walks past"]

import colab_recorder
importlib.reload(colab_recorder)
TRIAL_DIR = new_trial_dir()
rec = colab_recorder.start(data_dir=os.path.join(TRIAL_DIR, "quake_data"),
                           activity_dir=os.path.join(TRIAL_DIR, "activity"),
                           station=STATION, presets=PRESETS, protocol=PROTOCOL)
'''),
    md("""
**If Connect says USB is blocked** (by the browser or by Colab), record the sensor with `quakelog.py` in
Terminal on this computer instead, and keep using the panel's activity buttons. They use the same computer's
clock, so the times still line up. Afterwards, upload the sensor files in Part 2. The activity log from this
panel is already saved here, so you only need the `quake_data` zip.
"""),
    md("""
## Part 2. Only if the sensor was recorded outside Colab (Pi or Terminal)
Upload a zip of the `quake_data` folder. You can upload `activity_*.csv` files from `activity_log.py` in
the same pop-up. Skip this part if you recorded in Part 1.
"""),
    code("""
#@title Upload recordings
ADD_TO_LAST_TRIAL = True  #@param {type:"boolean"}
#@markdown On: the files join the most recent trial (e.g. you used the panel for activities and Terminal for
#@markdown the sensor). Off: they become a new trial.
import io, zipfile, shutil
from google.colab import files
if ADD_TO_LAST_TRIAL and list_trials():
    TRIAL_DIR = os.path.join(DATA_ROOT, list_trials()[-1])
else:
    TRIAL_DIR = new_trial_dir("uploaded")
data_dir = os.path.join(TRIAL_DIR, "quake_data"); act_dir = os.path.join(TRIAL_DIR, "activity")
os.makedirs(data_dir, exist_ok=True); os.makedirs(act_dir, exist_ok=True)
tmp = "/content/_upload"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
for name, data in files.upload().items():
    if name.endswith(".zip"):
        zipfile.ZipFile(io.BytesIO(data)).extractall(tmp)
    else:
        open(os.path.join(tmp, name), "wb").write(data)
# Activity logs go to activity/, everything else (sensor CSVs, station.json, events.log) to quake_data/.
for path in glob.glob(os.path.join(tmp, "**", "*"), recursive=True):
    if os.path.isdir(path) or "__MACOSX" in path:
        continue
    name = os.path.basename(path)
    if name.startswith("activity_") and name.endswith(".csv"):
        shutil.copy(path, act_dir)
    elif name.endswith((".csv", ".csv.gz", ".json", ".log")):
        rel = os.path.relpath(path, tmp).split(os.sep)
        rel = rel[1:] if len(rel) > 1 and rel[0] == "quake_data" else rel
        os.makedirs(os.path.join(data_dir, *rel[:-1]), exist_ok=True)
        shutil.copy(path, os.path.join(data_dir, *rel))
print("Trial folder:", TRIAL_DIR)
print("sensor files:", len(glob.glob(os.path.join(data_dir, "**", "*.csv*"), recursive=True)),
      "| activity logs:", len(glob.glob(os.path.join(act_dir, "*.csv"))))
""", hidden=True),
    md("""
## Part 3. Line it up in time and see what caused what
"""),
    code("""
#@title Load the trial and set t = 0
TRIAL = ""  #@param {type:"string"}
#@markdown Leave TRIAL empty for the most recent one, or paste a folder name from the list printed below.
T0 = "recording"  #@param ["recording", "activity"]
#@markdown recording = t = 0 at the first sensor sample; activity = at the first logged activity.

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import read_logs, calibrate as cal
importlib.reload(read_logs); importlib.reload(cal)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

print("Trials:", list_trials())
TRIAL_DIR = os.path.join(DATA_ROOT, TRIAL or list_trials()[-1])
print("Using", TRIAL_DIR)
df = read_logs.load(os.path.join(TRIAL_DIR, "quake_data"))
act_files = sorted(glob.glob(os.path.join(TRIAL_DIR, "activity", "*.csv")))
ev = cal.load_activity(act_files)
# Keep only activities that happened while the sensor was recording.
ev = ev[(ev.t_end_unix >= df.t_unix.min()) & (ev.t_start_unix <= df.t_unix.max())].reset_index(drop=True)
# Wrote events on paper instead? Build the table by hand:
# ev = cal.manual_events([("jump", "2026-10-12 08:15:03", None),
#                         ("walking", "2026-10-12 08:16:00", "2026-10-12 08:16:30")])

jd0 = cal.set_t0(df, ev, t0=T0)
print(cal.describe_t0(jd0))
print(read_logs.summary(df).to_string(index=False))
ev[["label", "kind", "t_start_s", "t_end_s"]].assign(jd_start=ev["jd_start"].map("{:.6f}".format))
"""),
    md("""
### The whole run on the t-since-t0 axis
Top three panels show x, y and z in g. The bottom panel shows vibration size with gravity removed
(0.25 s peaks). Grey bands are activities that lasted. Dashed lines are instant events.
For runs longer than about 30 minutes, use `x_unit="min"` and `step=10`.
"""),
    code("""
cal.add_motion(df)          # removes gravity, adds hx_g, hy_g, hz_g, amag_mg
cal.sta_lta(df)             # earthquake-style trigger ratio, used below
fig = cal.plot_overview(df, ev, jd0, x_unit="s")
plt.show()
"""),
    md("""
### What each activity did
- `peak_x_bg`: how many times bigger than the background the peak was.
- `would_trigger`: a basic STA/LTA earthquake detector would fire on it, which would be a false positive.
- `onset_lag_s`: when the sensor saw it minus when you logged it.
"""),
    code("""
table = cal.event_table(df, ev)
print(f"background: {table.attrs['background_rms_mg']:.2f} mg RMS ({table.attrs['background_from']})")
delay = cal.reaction_delay(table)
print(f"your logging delay (median over sync taps / jumps): {delay:+.2f} s")
table
"""),
    code("""
fig = cal.plot_impacts(table); plt.show()
fig = cal.plot_events(df, ev, same_scale=True); plt.show()
"""),
    md("""
### Vibrations you didn't log
These are trigger times outside every logged activity (quiet spans count as outside). Look them up:
a truck, a door somewhere else, a fridge? Add them to your notes and re-run.
"""),
    code("""
cal.unexplained_triggers(df, ev)
"""),
    code("""
#@title Save the results
res = os.path.join(TRIAL_DIR, "results"); os.makedirs(res, exist_ok=True)
table.to_csv(os.path.join(res, "event_impacts.csv"), index=False)
df[["t_s", "jd", "time_utc", "x_g", "y_g", "z_g", "amag_mg"]].to_csv(os.path.join(res, "recording_t0_jd.csv.gz"), index=False)
cal.plot_overview(df, ev, jd0).savefig(os.path.join(res, "overview.png"), dpi=120)
plt.close("all")
print("saved in", res)
if not SAVE_TO_DRIVE:  # not on Drive, so download a zip before the runtime resets
    from google.colab import files
    shutil.make_archive("/content/" + os.path.basename(TRIAL_DIR), "zip", TRIAL_DIR)
    files.download("/content/" + os.path.basename(TRIAL_DIR) + ".zip")
""", hidden=True),
]

nb = {
    "cells": cells,
    "metadata": {"colab": {"provenance": [], "toc_visible": True},
                 "kernelspec": {"display_name": "Python 3", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 0,
}
with open(OUT, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", OUT)
