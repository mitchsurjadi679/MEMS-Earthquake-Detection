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
