# Machine learning code that uses STEAD

How each project reads, cuts and scales the waveforms (with file:line links) is in [stead_data_handling.md](stead_data_handling.md), with runnable re-implementations in [stead_data_recipes.py](stead_data_recipes.py). How they train, and a bench for testing those choices one at a time, is in [stead_training_approaches.md](stead_training_approaches.md) and [stead_experiments.py](stead_experiments.py).


Checked 2026-10-07 by reading each repository's README (and, for SeisBench, its STEAD loader source). Nothing was cloned or run.

| # | Code | What it does with STEAD | Model | Fit for this project |
|---|------|-------------------------|-------|----------------------|
| 1 | [smousavi05/EQTransformer](https://github.com/smousavi05/EQTransformer) | Trained on STEAD (85% train / 5% val / 10% test). `ModelsAndSampleData/test.npy` lists the exact test trace names, so you can benchmark against the paper. | Attention-based deep net: earthquake detection + P and S picking | Best match for "earthquake vs not earthquake" on 60 s, 3-channel, 100 Hz windows, which is exactly the shape your logger cuts. Use its split so your XGBoost results are comparable. |
| 2 | [smousavi05/MagNet](https://github.com/smousavi05/MagNet) | Trained/tested on STEAD; test waveforms are retrievable from STEAD by `trace_name`. | CNN + LSTM magnitude regression | Useful once detection works and you want a magnitude estimate for the warning. |
| 3 | [seisbench/seisbench](https://github.com/seisbench/seisbench) | Has a built-in `seisbench.data.STEAD` loader (reads `merged.csv` + `merged.hdf5`) and ships pretrained pickers (EQTransformer, PhaseNet, GPD) with STEAD-trained weights. | Framework (PyTorch) with many models | Easiest way to load STEAD, resample, window and augment in Python. Good place to build the training pipeline that later feeds XGBoost features. |
| 4 | [jamm1985/seismo-performer](https://github.com/jamm1985/seismo-performer) | STEAD is one of three combined training sets (2.5 M STEAD samples: P, S, noise). Colab notebook included. | Small Performer and spectrogram-CNN (about 57k–176k parameters) | Relevant to "low cost": tiny models built from spectrograms, a realistic size for running on a Raspberry Pi. Uses 4 s windows, not 60 s. |
| 5 | [smousavi05/STEAD](https://github.com/smousavi05/STEAD) | The dataset's own repo, with Python (`h5py` + `pandas`) examples for selecting and reading earthquake and noise traces. | No model; data access code | Start here to download the noise chunk (chunk1, ~14.6 GB) plus one earthquake chunk instead of the full 85 GB. |

## What the five repos above don't do (corrected 2026-10-08)

The five repos above don't use XGBoost or MEMS sensors, but that was **not** true of the wider literature. The 2026-10-08 section below lists recent work that does both. The unit point still stands: STEAD traces are mostly broadband seismometer **velocity** counts (E, N, Z), while the ADXL345 records **acceleration** with a higher noise floor. Convert STEAD to acceleration (differentiate) or use unit-independent features, and add your own sensor noise to STEAD earthquakes as augmentation.

## Rejected during search

- sarvandani/deep_learning_classification_time_serie_data_seismic: uses synthetic signals, not STEAD.
- doziej84/seismoDL101: good signal/noise tutorial, but uses its own dataset, not STEAD.

## Added 2026-10-07: kaelynn-rose/Earthquake_Detection (suggested by Mitchel)

[github.com/kaelynn-rose/Earthquake_Detection](https://github.com/kaelynn-rose/Earthquake_Detection), checked via README, `earthquake_detection/data_preprocessing.py` and `earthquake_detection/architectures.py`.

- **STEAD use:** samples 400k earthquakes + all 235k noise traces, then trains on random 100k subsets (80/20 test). Not the EQTransformer split, so its numbers aren't directly comparable to other papers.
- **Models (Keras):** (1) one-conv-layer CNN on 300x200 grayscale spectrogram images of the **Z channel only**, `NFFT=256`, colour scale fixed to -10..25 dB/Hz: 99.01% accuracy, 76 false positives in ~20k; magnitude MAE 0.29. (2) LSTM on signal envelopes (1-50 Hz Butterworth bandpass -> Hilbert envelope -> 2 s rolling mean -> de-mean -> resample 6000 to 300 points): 97.06% accuracy.
- **Deployment:** FastAPI + Docker on AWS, plus a live demo on an IRIS SeedLink stream (Kilauea, HV.AHUD.EHZ) using 60 s windows that slide every 6 s.
- **Good for this project:** same 60 s / 100 Hz / earthquake-vs-noise framing as the logger; the envelope pipeline is cheap and its outputs make good XGBoost features; the sliding-window live loop is a template for the Pi.
- **Watch out:**
  - Pretrained weights won't transfer to ADXL345 data as-is. The fixed dB colour scale is tuned to STEAD seismometer counts, and acceleration in g sits at a completely different scale.
  - It uses only the vertical axis, ignoring the other two.
  - Rendering spectrograms through matplotlib is slow on a Pi.
  - The author notes it misses quakes that appear late in the window, because STEAD P arrivals cluster near 7 s. A live system would need random time-shift augmentation.
  - The repo has no LICENSE file, so by default you can read it and learn from it, but you can't copy the code into your project without the author's permission.

## Added 2026-10-08: recent work with XGBoost, MEMS or edge devices plus STEAD

Each item below was checked against the paper page or the repo README.

| Work | STEAD use | Model | Hardware / sensor | Code |
|------|-----------|-------|-------------------|------|
| **E3WS**, Lara, Bletery, Ampuero et al., JGR Solid Earth 2023, [doi:10.1029/2023JB026575](https://doi.org/10.1029/2023JB026575). Repo README updated April 2026. | Training data = Peru + Chile + Japan + **STEAD** | Ensemble ML (repo depends on `xgboost`) on temporal, spectral and cepstral features of **acceleration**, from 3 s of one station. The paper reports 99.9% earthquake/noise success with no false positives. | Single station; README has Raspberry Pi 4 install steps | [PabloELara/E3WS](https://github.com/PabloELara/E3WS). The detector is trained on **your own station's noise** (10+ days) plus their published earthquake feature vectors. |
| **TFEQ**, Wu, Khan & Kwon, Scientific Reports 2025, [s41598-024-82087-2](https://www.nature.com/articles/s41598-024-82087-2) | STEAD + NIED (Japan) + their own MEMS data, 2 s windows, 1–30 Hz bandpass, acceleration > 0.04 g | Transformer; compared against CRNN and MCNN | CrowdQuake: 8000+ MEMS IoT sensors in South Korea | [Amin-228/TFEQ-for-EQ_detection](https://github.com/Amin-228/TFEQ-for-EQ_detection): Jupyter notebooks, no license, 3 stars |
| **MCU-Quake**, Geng et al., Communications Earth & Environment 2025, [s43247-025-02003-y](https://www.nature.com/articles/s43247-025-02003-y) | Trained on Utah (UUSS); **tested on STEAD**: 98.0% precision, 96.4% recall | 2,693-parameter 1D CNN (about 10 KB) | Runs on **ESP32-S3** and Arduino Nano 33 BLE (about $6 MCU); Pi 4B benchmark | ScienceDB [doi:10.57760/sciencedb.10775](https://doi.org/10.57760/sciencedb.10775) |
| **Rehman, Baruah & Bora**, Journal of Seismology 2026, [s10950-026-10443-y](https://link.springer.com/article/10.1007/s10950-026-10443-y) | STEAD, event-level train/test split | **XGBoost**, Random Forest, SVM, kNN, ANN on MFCC + spectral-distance P-wave features, explained with SHAP. RF 88.3% accuracy; XGBoost best ROC-AUC (94.4%) and efficient for magnitude regression. | n/a | None public; features available on request |
| **Ravishan et al.**, Scientific Reports 2026, [s41598-026-42568-y](https://www.nature.com/articles/s41598-026-42568-y) | STEAD-trained PhaseNet/EQTransformer used to **label** New Zealand data | 38k-parameter CNN, 97.2% accuracy, 1% of noise misread as P | **Raspberry Pi 5**, 6.5 ms per inference; qualitative tests on Raspberry Shake (MEMS) | On request only |
| **LEQNet**, Lim et al., Frontiers in Earth Science 2022, [10.3389/feart.2022.848237](https://doi.org/10.3389/feart.2022.848237) | Trained on 50k quakes + 50k noise from STEAD | EQTransformer shrunk 88% (40k parameters) with nearly the same F1 | Aimed at low-power devices | [LEQNet/LEQNet](https://github.com/LEQNet/LEQNet) |

**Most relevant to this project: E3WS.** It already does what this project plans: tree-ensemble/XGBoost on hand-made features, acceleration input, STEAD mixed with other data, a detector trained on the local station's own noise, and a Raspberry Pi setup. The novelty therefore can't be "first XGBoost on STEAD". It has to be something like a <$20 ADXL345 instead of a proper accelerometer, or a specific false-alarm reduction method measured against E3WS.

### Useful but not STEAD
- Lee, Sim, Ahn & Kwon, IEEE BigData 2022: an open **MEMS** earthquake/non-earthquake/noise dataset from CrowdQuake ([doi:10.1109/BigData55660.2022.10020481](https://doi.org/10.1109/BigData55660.2022.10020481)). The download location wasn't found on the abstract page.
- Esposito et al., Data in Brief 2024: a low-cost MEMS accelerometer dataset recorded during earthquakes in central Italy ([PDF](https://iris.univpm.it/bitstream/11566/327093/1/Esposito_Low-cost-MEMS-accelerometers_2024.pdf)).
- Erdoğan & Narin, Sensors 2025 ([25/21/6671](https://www.mdpi.com/1424-8220/25/21/6671)): Random Forest on EMD+DWT features, earthquake vs noise, but on LEN-DB rather than STEAD.
- Moiz et al., Discover Geoscience 2026 ([10.1007/s44288-025-00372-7](https://doi.org/10.1007/s44288-025-00372-7)): RF/XGBoost classifying footsteps, bicycles and vehicles from a geophone. These are exactly the false-alarm sources a home sensor will see.

### Not checked
- Springer [s10518-026-02403-1](https://link.springer.com/article/10.1007/s10518-026-02403-1) (physics-informed single-station detection and magnitude, 2026): the page couldn't be read because the site was rate-limiting.
