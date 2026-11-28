# Low-cost on-site earthquake detection with a MEMS accelerometer

Can a single ADXL345 accelerometer (about USD 5) next to an Arduino or ESP32 and a
Raspberry Pi detect a local earthquake reliably, and raise the alarm sooner than a
networked early-warning system near the epicentre, where telemetry and central
processing make the network late? Sites: the Jakarta to Bandung region, Java, Indonesia.

Author: Mitchel. Mentor: Chima McGruder (Indigo Research).

## What's here

| Folder | What it holds |
|---|---|
| `hardware/logger/` | ADXL345 at 100 Hz (STEAD's rate) → USB → Raspberry Pi, hourly CSV files, auto-start on boot |
| `hardware/logger_hires/` | Same, but samples at 1600 Hz and sums 16 at a time to 100 Hz for about 4x lower noise |
| `hardware/logger_1hz/` | 1 Hz summary logger for long, low-storage noise baselines |
| `hardware/calibration/` | Calibration and activity-tagging tools (Colab notebook included) |
| `stead/` | How published STEAD projects read and train on the data, re-implemented recipes, and an experiment bench |
| `eqtransformer_test/` | Runs the open-source EQTransformer (Mousavi et al. 2020) on STEAD traces at clean and simulated-MEMS quality |
| `ondevice/` | On-node detector: trains and tests detection rate, false alarms per hour and delay; exports the model for the ESP32 |
| `firmware/esp32_detector/` | ESP32 sketch that runs the detector on the board, with no server or internet |

## On-node detection, quick start

```
pip install numpy scipy pandas scikit-learn xgboost h5py
python ondevice/train_eval.py --quick      # synthetic stand-in data, about 10 s
python ondevice/test_parity.py             # checks the ESP32 C code matches Python (needs gcc)
```

See `ondevice/README.md` for real data (STEAD plus your own logger noise) and putting the model on the ESP32.

## Data and models (not in this repo)

- STEAD: https://github.com/smousavi05/STEAD (about 85 GB; put it outside the repo)
- EQTransformer weights and sample data: https://github.com/smousavi05/EQTransformer (`ModelsAndSampleData/`, MIT licence)

## Running the EQTransformer test

```
pip install tensorflow tf_keras h5py pandas scipy obspy tqdm matplotlib
python eqtransformer_test/eqt_mems_test.py --hdf5 merged.hdf5 --csv merged.csv \
    --model EqT_original_model.h5 --model2 EqT_model_conservative.h5 \
    --utils_dir <EQTransformer>/EQTransformer/core --test_list test.npy --n 2000 --out results
```
