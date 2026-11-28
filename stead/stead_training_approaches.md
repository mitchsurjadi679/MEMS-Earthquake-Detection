# How the STEAD projects train their models, and how to test which choices work

Companion to [stead_data_handling.md](stead_data_handling.md), which covers how the data is read and cut. This file covers training: what each project optimizes, how it stops, how it handles imbalance, how it splits and picks a model, and how it combines models. Section 3 turns every difference into a switch in [stead_experiments.py](stead_experiments.py), so you can test the choices one at a time on your own data.

Code links are pinned to the commits I read on 2026-10-08/10 (E3WS `cf927a5`, Kaelynn Rose `f73ea31`, LEQNet `5267199`, TFEQ `f958366`). MCU-Quake, Ravishan and Rehman come from their papers, since their code isn't public or isn't reachable from here.

---

## 1. Side by side

| Project | Model | Trained to output | Optimizer and learning rate | When training stops | Class imbalance | Train/test split | Combines models? | Final decision |
|---|---|---|---|---|---|---|---|---|
| **E3WS** | XGBoost after `StandardScaler`, 140 features | noise / P / S per 10 s window | XGBoost: learning rate 0.05, 6000 trees, depth 4 ([L165–170][e3-xgb]) | fixed 6000 trees, no early stopping in the script | none: 900,000 noise windows go in as they are | the training script fits on every quake and noise file it loads; the line that kept only the training stage is commented out ([L140–148][e3-fit], fit at L183) | magnitude uses stacked XGBoost models, one per second after P (`*_StackingXGB_7tp3…7`) | mean of last 3 windows ≥ 0.8 ([E3WS_rt.py L186–191][e3-alarm]) |
| **Kaelynn Rose** | CNN on spectrogram images; LSTM on envelopes ([architectures.py L43–89][kr-arch]) | quake / noise (sigmoid), plus magnitude regression | Adam; 1e-5 for the CNN (50 epochs) and LSTM (100 epochs), 1e-4 for magnitude | stops after 10 epochs without val-loss improvement and keeps the best weights; LR ×0.1 after 3 flat epochs ([L11–35][kr-cb]) | 100,000-trace subsample weighted so quakes and noise are about equal | random 90/10, then 10% of train for validation, `random_state=0` ([training_utils.py L26–27][kr-split]) | no | 0.5 threshold |
| **LEQNet** | EQTransformer cut to 40k parameters | 3 outputs: detection, P, S curves | Adam 1e-3, stepped down after epochs 20/40/60/90 ([LEQNet_utils.py L2630–2644][lq-lr]) plus LR ×0.32 on plateaus ([trainer.py L503–506][lq-cb]) | 12 epochs without improvement ([L61][lq-def]) | class weights 0.11 / 0.89 ([L325][lq-cw]); loss weights 0.05 / 0.40 / 0.55 for detection / P / S ([L54][lq-def]) | 85/5/10 by **shuffled trace name** ([L458–464][lq-split]) | no | threshold on the detection curve |
| **TFEQ** | Transformer, CRNN, multi-branch CNN (M_CRNN: one conv branch per axis, then joined) | quake / noise (log-softmax) | Adam 1e-3, 200 epochs, batch 128, seed 42 (M_CRNN notebook, cell 3) | fixed epoch count; test accuracy is printed every epoch | none stated | random window split (`train_test_split`, 20% test, In_progress notebook cell 5); M_CRNN loads ready-made train/test files | a 15-tree random forest labels unlabelled windows first (`save_code/04_assign_initLabel`); MC dropout (10 passes) gives uncertainty | 0.5, or averaged MC-dropout passes |
| **MCU-Quake** (paper) | 2,693-parameter 1D CNN found by evolutionary search | an embedding; quake vs noise by distance to class centres | search: 256 candidates, up to 8 generations; fitness = accuracy + size + latency | end of search | balanced by construction: groups of four (a record, one of the same class, one of the other class, a noise slice) | Utah train/validation, then tested on 76,374 STEAD traces | no | per-second sliding window on the ESP32-S3 |
| **Ravishan** (paper) | 3-layer CNN, 38k parameters | noise / P / S on 2 s segments | Adam 0.002, weight decay 0.0008 (grid search), batch 1024, 100 epochs | fixed | about half the segments are noise | random 70/15/15 (split by date was tried and dropped) | no; sweeps filter counts 44→8 with 10 seeds each | 2 s windows every 0.6 s |
| **Rehman** (abstract) | XGBoost, RF, SVM, kNN, ANN | quake class and magnitude | not stated | not stated | not stated | **by event** | compares them; SHAP explains features | XGBoost best ROC-AUC 94.4% |
| **SeisBench benchmark** ([arXiv 2110.13671](https://arxiv.org/abs/2110.13671)) | 6 published pickers, retrained the same way | detection and picks | Adam, batch 1024, learning rate picked from {1e-2, 1e-3, 1e-4} on the dev set | best dev-set epoch | per dataset | each dataset's own train/dev/test | no; it is a fair-comparison method | thresholds tuned on the dev set, never the test set |

[e3-xgb]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/pb_save_DET_model.py#L165-L170
[e3-fit]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/pb_save_DET_model.py#L140-L148
[e3-alarm]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/E3WS_rt.py#L186-L191
[kr-arch]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/earthquake_detection/architectures.py#L43-L89
[kr-cb]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/earthquake_detection/architectures.py#L11-L35
[kr-split]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/earthquake_detection/training_utils.py#L26-L27
[lq-lr]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/LEQNet_utils.py#L2630-L2644
[lq-cb]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/trainer.py#L503-L506
[lq-def]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/trainer.py#L34-L61
[lq-cw]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/trainer.py#L325
[lq-split]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/trainer.py#L458-L464

### Things in the code that affect how far to trust the reported scores

- **Three of the four repos split by trace or by window, not by earthquake.** Kaelynn Rose and LEQNet shuffle trace names; TFEQ shuffles windows. One quake recorded at five stations can then sit in both training and test, and TFEQ's overlapping windows can be near copies of each other. Rehman splits by event, which is the safer choice. The bench's `split` switch shows how much a leaky split flatters a model.
- **TFEQ checks the test set every epoch** (M_CRNN cell 3). If the epoch count or model was chosen by looking at that number, the test set has quietly become a validation set.
- **TFEQ's M_CRNN has its RNN layer commented out** in `forward`, so it is really three per-axis CNN branches joined by dense layers.
- **E3WS trains a fixed 6000 trees with no held-out check** in the training script. The paper reports its test results separately; I couldn't fetch the full paper to see how the split was made.
- **SeisBench found that what a model is trained on matters more than which model it is.** Models trained on STEAD or INSTANCE carried over to other regions best, and the spread of distances in the training data mattered most. They don't report repeated runs with different seeds.

---

## 2. What actually differs between them

Each row is a choice the projects make differently. The last column is the switch that tests it in `stead_experiments.py` (`python stead_experiments.py --list` prints them all).

| Choice | What the projects do | Why it matters for your sensor | Switch |
|---|---|---|---|
| Model family | trees (E3WS, Rehman), CNN/LSTM (Kaelynn), transformer (TFEQ), tiny CNN (MCU-Quake, Ravishan) | Trees are cheap on a Pi and work on features; CNNs need raw windows and much more data | `model` |
| What the model sees | 140 features (E3WS), spectrogram image (Kaelynn CNN), envelope (Kaelynn LSTM), raw waveform (the rest) | Features can be built to ignore units (counts vs g) | `input`, `feature_set` |
| Window length | 2 s (TFEQ, Ravishan), 7 s (MCU-Quake), 10 s (E3WS), 60 s (Kaelynn, LEQNet) | Short windows react faster but see less context | `window_s` |
| Where training windows sit | end 0.5–4 s after P (E3WS), P anywhere (LEQNet), start at P (TFEQ, Ravishan) | Decides whether the model learns the *first* seconds of a quake, which is all a warning has | `placement` |
| Filter band | 1–7 Hz (E3WS detection), 1–20 Hz (Ravishan), 1–30 Hz (TFEQ), none (MCU-Quake) | Footsteps and doors are mostly above 10 Hz; trucks sit at 4–15 Hz | `band` |
| Taper | 5% at both ends (E3WS) | Tapering the end of a live window dims the newest samples, where the P onset is | `taper` |
| Scaling | per channel std (LEQNet), max after P (MCU-Quake), `StandardScaler` on features (E3WS) | Per-channel scaling erases the vertical-vs-horizontal ratio that polarization features rely on | `normalize` |
| Noise class | the station's own 10+ days (E3WS), STEAD noise (Kaelynn, LEQNet), noise before P (MCU-Quake) | Your false alarms come from *your* room, not from STEAD stations | `noise_source` |
| Augmentation | shift, add event, Gaussian noise, dead channel, gaps (LEQNet); white noise (Ravishan) | Burying STEAD quakes in ADXL345 noise teaches what a quake looks like on your sensor | `augment` |
| Imbalance | class weights (LEQNet), none (E3WS) | Real life is almost all noise | `neg_ratio`, `balance` |
| Learning from mistakes | none of the projects I read do this | Retraining on the model's own false alarms is a standard way to cut them | `hard_negatives` |
| Alarm rule | 3 windows averaging ≥ 0.8 (E3WS), single window (others) | This is the cheapest false-alarm cut, paid for in delay | `alarm` |
| Split | by trace, by window, by event | Decides whether the score can be trusted at all | `split` |

---

## 3. Using the bench for your three goals

The bench trains on STEAD quakes plus noise and tests on held-out streams, stepping 1 s at a time like a live detector. Every result has three parts:

- **window scores:** MCC and PR-AUC, with quake windows being the 0.5–4.5 s after P;
- **alarm scores:** share of quakes detected within 10.5 s, median delay, and false alarms per hour on your own noise and on STEAD noise;
- **situation slices:** detection by SNR, magnitude and sensor type; detection of STEAD quakes buried in your sensor noise at −5 to 20 dB; and false alarms per disturbance type (footsteps, trucks, doors, machines, bumps).

The baseline is E3WS's recipe: XGBoost with E3WS's settings (500 trees instead of 6000 to keep runs short; `--trees 6000` restores it), 10 s windows ending 0.5–4 s after P, 1–7 Hz, a 5% taper at both ends, and the 3-window ≥ 0.8 rule. Two deliberate changes from E3WS: noise from both STEAD and your logger, and class weights on.

### 3.1 Modify a current model with your own ideas

Each idea below is one switch away from the E3WS baseline, so its effect is isolated:

```bash
python stead_experiments.py --only taper           # does sparing the newest samples speed up detection?
python stead_experiments.py --only normalize       # does keeping axis ratios (shared) beat per-channel scaling?
python stead_experiments.py --only feature_set     # does dropping the features that change with units (counts vs g) help?
python stead_experiments.py --only augment         # does burying STEAD quakes in your noise help detection there?
python stead_experiments.py --only hard_negatives  # does retraining on its own false alarms cut them?
```

To stack improvements, change the baseline with `--set` and test the next idea on top. For example, keep the start-only taper and then test augmentation:

```bash
python stead_experiments.py --set taper=start --set normalize=shared --only augment
```

### 3.2 Combine models

Three combinations are built in:

- **`vote`:** averages the probabilities of XGBoost, a random forest and logistic regression. These models make different kinds of mistakes, so averaging tends to smooth out one-off false alarms.
- **`stack`:** XGBoost, a random forest and a small neural net feed a logistic regression that learns how much to trust each. Its internal folds are split by earthquake, so it can't learn from leaked copies. E3WS uses stacking for magnitude.
- **`cascade`:** a classic STA/LTA trigger must fire first, set loosely enough to keep 95% of training quakes, and only then does XGBoost decide. This is the usual two-stage design for cheap hardware, since the Pi only runs the model when something moves.

Run `python stead_experiments.py --only model` to compare them against the single models and against `stalta` (the trigger alone). To add another combination, such as TFEQ's per-axis branches (three models, one per axis, joined by a final model), add a branch to `build_estimator` in `stead_experiments.py`.

### 3.3 Find which choice works in which situation

- **One change at a time** is the default. Use `--only` to choose factors.
- **Two choices that may interact** go through `--grid`. For example, `--grid normalize,noise_source` checks whether scaling matters more when the noise class includes your logger, whose units differ from STEAD's.
- **Read the slice tables** under each factor in `summary.md`. A setting can raise overall MCC while making footstep false alarms worse, or help high-SNR quakes while missing faint ones. The slices show that.
- **Trust a difference only when it is bigger than the ± spread across seeds.** Use `--seeds 5` before concluding anything.

Rules the bench keeps so comparisons are fair. They come from SeisBench and from the pitfalls above:

1. Split by earthquake (`source_id`), STEAD noise station and logger chunk. Never split by window.
2. Every setting is scored on the same held-out streams.
3. Settings are compared at fixed thresholds, so nothing is tuned on the test set.
4. Results are reported over several seeds as mean ± spread.
5. The headline is false alarms per hour and detection rate, not accuracy. Accuracy looks excellent when 99% of windows are noise.

---

## 4. Running it on real data

```bash
# STEAD accelerometer (HN) traces only, your logger noise, 5 seeds
python stead_experiments.py --stead merge.hdf5 merge.csv \
    --stead-query "receiver_type == 'HN'" --noise-query "receiver_type == 'HN'" \
    --logs ../prototype/logger/data --seeds 5 --out results_real
```

- `--n-quake` / `--n-noise` set how many STEAD traces are loaded (default 3000 / 2000).
- `--log-labels labels.csv` lets the results name what set off each false alarm. The CSV has one row per activity you noted while logging, in the columns `start_utc,end_utc,kind` (for example `2026-10-12 08:15:00,2026-10-12 08:15:20,footsteps`). Without it, logger noise is reported as one "unlabelled" group.
- Logger data is cut into chunks of up to 10 minutes, and each chunk is a split group, so neighbouring seconds never land on both sides of the split.
- `--quick` and `--trees` make test runs faster. Features are computed once per setting that changes them and then reused.
- Output: `summary.md` (tables), `results.csv` (one row per setting and seed) and `slices.csv` (situation breakdowns).

A suggested order, cheapest and most informative first:

1. `--only noise_source,augment,hard_negatives`: what your own noise does for false alarms.
2. `--only alarm`: the false-alarm vs delay trade-off.
3. `--grid normalize,feature_set` (or `--only normalize,feature_set`): whether the STEAD counts vs ADXL345 g units gap matters.
4. `--only model`: whether anything beats XGBoost, including vote, stack and cascade.
5. `--only taper,window_s,placement`: speed of detection.

---

## 5. What the synthetic run shows

With no data files, the bench makes stand-in data. Quakes have P and S packets, STEAD-like P times and random station gains. The "own sensor" is ADXL345-like noise in g with footsteps, trucks, doors, machines and desk bumps. An example run is in [experiments/synthetic_demo/summary.md](experiments/synthetic_demo/summary.md).

It was made with `--quick` (smaller data, 2 seeds) and behaves as expected, which is all it is for:

- The alarm rule trades detection for false alarms.
- The STA/LTA trigger on its own fires on trucks and doors.
- With `normalize=none` the model learns "tiny numbers mean noise" from the g-vs-counts gap and misses every quake buried in sensor noise.
- The leaky `window` split scores higher than the honest event split. **The stand-in data is made up, so none of its numbers say which method is better for real quakes or for your sensor.** Only a run on STEAD plus your logger data can show that.
