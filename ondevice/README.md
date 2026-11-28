# On-node detection

Code for detecting earthquake P-waves on the ESP32 itself, from one ADXL345, with no
server and no internet. The goal at this stage is detection only: catch as many real
quakes as possible, with as few false alarms as possible, as soon as possible after
the P-wave arrives. Alerting people is a later step.

Each result is reported as three numbers:

| Number | What it means |
|---|---|
| Detected | share of test quakes the node catches, within 3 s of the P-wave |
| False alarms per hour | how often noise (footsteps, trucks, doors, machines, bumps) is mistaken for a quake |
| Delay | seconds from the P-wave reaching the sensor to the node's decision |

## How it works

```
ADXL345, 100 Hz, g
  -> band-pass 1-7 Hz (two biquad filters)
  -> pick windows to check:
       trigger mode: STA/LTA trigger (0.5 s / 10 s, on at 2.0) starts a window   [two-stage]
       scan mode:    a window every 0.5 s, no trigger
  -> 15 features of the window (Pd, tau_c, peak acceleration, vertical/horizontal ratio, ...)
  -> small XGBoost model (150 trees, depth 3) -> score 0..1
  -> detection if score >= threshold, at most one per 5 s
```

Every step runs sample by sample on the board. `node_dsp.py` (Python, for training and
testing) and `../firmware/esp32_detector/node_dsp.h` (C, for the ESP32) do the same thing.
`test_parity.py` checks that they agree.

## The solutions in the project doc, and where they are in the code

| Solution | Where |
|---|---|
| Train on your own site's noise | `train_eval.py --logs <logger folder>`: the "no quake" class is your own ADXL345 noise |
| Bury STEAD quakes in your own noise | `train_eval.quake_stream`: each STEAD quake is added to your noise at -5 to 20 dB SNR and rounded to the ADXL345's 0.0039 g step |
| Filter before detecting | `node_dsp.band_sos`: 1-7 Hz band-pass |
| P-wave features MEMS sensors measure well | `node_dsp.window_features`: 15 features, listed in `node_dsp.FEATURES` |
| Two-stage detection | `--modes trigger` (STA/LTA, then the model), compared with `--modes scan` (model only) |
| Shorter decision window | `--windows 0.5,1,2,3`: each window length is trained and tested |
| 2-of-3 sensor voting | `train_eval.evaluate`: each test quake is played on 3 sensors; a detection needs 2 within 1 s |
| Fit the model on the ESP32 | `export_esp32.py`: writes the trees as C tables (about 45 KB of source, 150 trees) |
| Measure the detection rate | `train_eval.py` prints and saves all three numbers; the threshold is picked from a false-alarm target |

## Run it

Needs Python 3.10+, `numpy scipy pandas scikit-learn xgboost` (and `h5py` for STEAD), and
`gcc` for the parity test.

```
pip install numpy scipy pandas scikit-learn xgboost h5py

# 1. a first look on synthetic stand-in data (about 10 s)
python ondevice/train_eval.py --quick

# 2. real data: STEAD quakes buried in your own logger noise
python ondevice/train_eval.py --stead merge.hdf5 merge.csv --logs path/to/quake_data

# 3. check the C code matches the Python code (needs gcc)
python ondevice/test_parity.py

# 4. put the setting you choose on the ESP32
python ondevice/export_esp32.py --model results_ondevice/model_trigger_W1.json \
    --config results_ondevice/config_trigger_W1.json
# then open firmware/esp32_detector/esp32_detector.ino in the Arduino IDE (board: ESP32 Dev Module)
```

Useful options for `train_eval.py`: `--windows 1,2`, `--modes trigger`, `--fa-per-day 0.5`
(the false-alarm target used to set the threshold), `--log-labels labels.csv` (marks
footsteps, doors and so on in your logs), `--stead-query "source_distance_km < 50"`.

## Results so far (synthetic data only)

`example_results_synthetic.md` has a full run on synthetic stand-in quakes and noise. It
shows the code works end to end and how to read the tables. **It is not evidence about
real quakes or your sensor.** Two things it does show, worth checking on real data:

- The STA/LTA trigger alone fires on about 35 false triggers per hour of noise; the model
  removes nearly all of them while keeping most quakes (trigger mode, 1 s window: 88%
  detected, 0 false alarms in 2 test hours, 1.1 s median delay).
- Scan mode catches more quakes buried in noise, but checks a window every 0.5 s, so it
  has many more chances to raise a false alarm.

A threshold of 0.999 in the tables means even the strictest threshold tried still gave
false alarms on the validation noise.

## Limits

- **Synthetic data is only a stand-in.** Real numbers need STEAD plus hours of your own
  ADXL345 noise from the place the sensor will sit.
- **The voting test is optimistic.** It uses 3 different noise recordings, so a truck or a
  door never shakes all 3 sensors at once. Record all 3 sensors together to test it properly.
- **STEAD quakes are not ADXL345 recordings.** Burying them in your noise is the closest
  stand-in, but small local quakes recorded by a MEMS sensor are the real test.
- **Delay is measured from the P-wave reaching your sensor**, not from when the quake
  started. To compare with BMKG's InaEEWS (first alert about 6 s after the quake starts),
  add the P-wave's travel time from the epicentre to your sensor.
- **The firmware has not been run on a board yet.** The C detector is tested against
  Python on a computer; the sensor-reading part reuses the logger's tested code, but the
  whole sketch still needs a first test on a real ESP32.
- The model in `firmware/esp32_detector/` was trained on synthetic data and is only a
  placeholder. Export again after training on real data.

## Files

| File | What it does |
|---|---|
| `node_dsp.py` | The detector's signal processing, features and trigger (Python) |
| `train_eval.py` | Builds training data, trains, picks the threshold, tests, writes the report |
| `export_esp32.py` | Writes `detector_config.h` and `model.h` for the ESP32 |
| `test_parity.py` | Compiles the C detector on your computer and compares it with the Python one |
| `example_results_synthetic.md` | Example report from synthetic data |
| `../firmware/esp32_detector/` | ESP32 sketch, the C detector (`node_dsp.h`) and the generated headers |
| `../firmware/host_test/run_node.c` | Runs the C detector on a computer, used by the parity test |
