# Calibration trial: Julian-Date time axis + activity log, all in Colab

Two goals from your notes:
1. Put the seismic activity curve on a common time scale: Julian Date, with t = 0 at the start of recording.
2. Write down what you do during a trial run, so you can see which activity causes which signal.

**Open `calibration_colab.ipynb` in Colab (File → Upload notebook) and run it top to bottom.**
That one notebook does everything. Nothing else needs uploading.

| Part | What happens |
|---|---|
| Setup | Writes the helper code into Colab and saves trials to *My Drive/quake_trials* (or to the runtime only) |
| 1. Record | A panel reads the Arduino over USB **from the browser** and has buttons to log what you're doing, or a guided trial |
| 2. Upload | Only when the sensor was recorded elsewhere (the Pi, or `quakelog.py` in Terminal) |
| 3. Analyse | t = 0 and Julian Date, an overview plot with your activities drawn on it, a table of each activity's effect, your reaction delay, and vibrations you didn't log |

## What you need

- **Chrome or Edge on a computer.** The browser reads the USB port itself (Web Serial). Safari and Firefox
  can't do this.
- The Arduino already flashed with `logger/arduino/quakelog_adxl345/quakelog_adxl345.ino` (one time, in the
  Arduino IDE).
- Arduino IDE's Serial Monitor closed, and `quakelog.py` not running. Only one program can use the port at a time.

## Recording a trial (Part 1)

1. Run the recorder cell. Click **Connect Arduino (USB)** and pick the Arduino. On a Mac it's usually
   *usbmodem…* or *USB Serial*.
2. Check that the rate shows about 100 Hz. Stomp near the sensor and a spike should appear in the vibration strip.
3. Click **Run guided trial**. It tells you what to do and logs the times itself, in about 10 minutes:
   a quiet baseline, 3 sync taps, typing, walking, 3 jumps, stomps at 1 m and 3 m, a door, a dropped book,
   someone walking past, and another quiet baseline. Before each action it beeps 3, 2, 1, NOW. Do the
   action on NOW. Edit `PROTOCOL` in that cell to change the steps.
   Or log things yourself: a preset button or **Mark now** for an instant, **Start** and **End** for
   something that lasts.
4. Click **Stop and save**, then run Part 3.

Sensor samples and activity clicks are timed by the same clock (your computer's), so they line up exactly.
Files are written every second in the same formats as `quakelog.py` and `activity_log.py`:

```
quake_trials/trial_<UTC time>/quake_data/<date>/TRIAL_<time>Z.csv   pi_time_unix, seq, x, y, z
quake_trials/trial_<UTC time>/activity/activity_<time>.csv          t_unix, jd, t_rel_s, kind, label
quake_trials/trial_<UTC time>/results/                              written by Part 3
```

Don't re-run the recorder cell or run other cells while recording. **Download a backup copy** saves
everything the panel has received, straight from the browser.

**If Connect says USB is blocked:** I couldn't test the panel inside Colab itself, only in Chrome with a
simulated Arduino. If Colab blocks USB access from its output area, the panel says so. In that case, run
`quakelog.py` in Terminal on the same computer and keep using the panel's activity buttons, which use the
same clock. Then upload the `quake_data` zip in Part 2 with "add to last trial" ticked.

## What Part 3 shows

- **Overview plot.** x, y and z in g, plus the vibration level, on a "seconds since t = 0" axis. The Julian
  Date of t = 0 is in the title. Grey bands are activities that lasted. Dashed lines are instant events.
- **Event table.** One row per activity: peak and RMS vibration in milli-g, how many times above the
  background it was, main axis, dominant frequency, and `would_trigger`. That last column says whether a
  basic STA/LTA earthquake detector would have fired, which would be a false positive.
- **Your logging delay.** The median time between when you logged a sync tap or jump and when the sensor saw
  it. In guided mode this is mostly your reaction time (about 0.2 to 0.5 s).
- **Impact chart.** Activities ranked by how far they stand out from the background.
- **Unexplained triggers.** Vibrations during nothing you logged. These are worth looking up.

## How the time scale works

- Julian Date: `jd = unix_seconds / 86400 + 2440587.5` (UTC). `read_logs.load()` adds it.
- t = 0 defaults to the first sensor sample. The `T0` setting can instead put it at the first logged activity.
  In code, `cal.set_t0(df, ev, t0=...)` also takes a Julian Date or a UTC time.
- `t_s = (jd - jd0) * 86400` is seconds since t = 0. A float64 Julian Date is accurate to about 40 microseconds,
  far finer than the 10 ms between samples.
- If you wrote events on paper, `cal.manual_events([...])` builds the events table from UTC times or Julian
  Dates. There's an example in Part 3.

## Files

| File | What it is |
|---|---|
| `calibration_colab.ipynb` | The notebook. It has its own copies of the three `.py` files below |
| `colab_recorder.py` | The recorder panel (browser USB reading, activity buttons, guided trial) and the code that saves files |
| `calibrate.py` | Time scale, activity table, measurements and plots |
| `activity_log.py` | Terminal version of the activity log, for when Colab isn't an option (e.g. on the Pi) |
| `build_colab_notebook.py` | Rebuilds the notebook after any of the `.py` files change (`python3 build_colab_notebook.py`) |

Long unattended recordings (days or weeks) still belong on the Raspberry Pi with `quakelog.py`. A browser
tab and a Colab session aren't meant to run that long. Use Part 2 to analyse those files here.

## Tested

- I ran the whole notebook top to bottom with Colab, Drive and the upload dialog stood in for, and with the
  panel driven in Chrome by a simulated Arduino. The simulated Arduino streamed at 100 Hz, dropped 20 samples
  once, and "reacted" 0.3 s after each NOW. Every sample was saved, the gap was reported, and the measured
  delays were 0.32 to 0.40 s. That matches the simulated 0.3 s reaction plus the simulated USB delay.
- The upload path ran with a synthetic 9-minute recording. The notebook placed t = 0 at the correct Julian
  Date and found the one vibration that wasn't logged.
- Not tested: real Colab, and a real Arduino through Colab. See "If Connect says USB is blocked" above.
