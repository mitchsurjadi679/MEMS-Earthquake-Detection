# How the STEAD projects handle waveform data

This guide is about the data, not the models (training is in [stead_training_approaches.md](stead_training_approaches.md)). For each project it shows what goes in, where in the code each waveform is read, cut, cleaned and scaled, how many samples were used, and which tricks are worth copying.

The companion script, [stead_data_recipes.py](stead_data_recipes.py), rewrites each idea from scratch in plain numpy/scipy so you can run it, change it, and do it your own way. Every function in it names the project and line it mirrors.

**Sources.** Code was read at these commits: E3WS `cf927a5` (Apr 2026), Kaelynn Rose `f73ea31` (May 2025), LEQNet `5267199` (Apr 2022), TFEQ `f958366` (Nov 2024). MCU-Quake's code host (ScienceDB) is blocked from this environment, so that section and Ravishan et al. come from the papers' Methods. Rehman et al. is paywalled, so only the abstract was available. Line links below go to those exact commits.

---

## 0. What one STEAD trace is

Every project starts from the same object. Reading it follows the STEAD README example: filter rows in `merge.csv`, then fetch only those traces from `merge.hdf5`.

```python
df = pd.read_csv("merge.csv")
names = df.query("trace_category == 'earthquake_local' and source_magnitude >= 3")["trace_name"]
with h5py.File("merge.hdf5", "r") as f:
    ds = f["data/" + names.iloc[0]]
    x = np.array(ds)            # shape (6000, 3): 60 s at 100 Hz, columns E, N, Z
    p = ds.attrs["p_arrival_sample"]   # sample index, divide by 100 for seconds
```

- **Units: raw instrument counts.** STEAD does not remove the instrument response. The README shows how to convert to acceleration, velocity or displacement with ObsPy and the IRIS station response.
- **Instrument type is in `receiver_type`.** A 998-row sample of STEAD metadata (in Kaelynn Rose's repo, `example_metadata/example_data.csv`) contains HH 484, BH 207, EH 205, **HN 94**, SH 8. `HN` means a strong-motion **accelerometer**, which is the same physical quantity your ADXL345 measures. Filtering on `receiver_type == 'HN'` should give you roughly 9% of STEAD that is acceleration to begin with (that figure comes from this sample, not the full dataset).
- **P arrives early.** In the 607 earthquake rows of that same 998-row file, `p_arrival_sample` runs from 372 to 1,119 (3.7 s to 11.2 s) with a median of 691 (6.9 s), out of 6,000 samples (60 s). Kaelynn Rose reports the same pattern on her 100,000 traces, an average of about 7 s. Any model trained on raw STEAD windows learns "quakes start near the beginning". Three of the projects below fix this explicitly: E3WS cuts windows that end just after P, LEQNet randomly shifts each quake, and Ravishan et al. randomly shift each segment.
- **Some noise traces are fake 3-channel.** For single-channel stations, STEAD copies Z into E and N (under 4% of noise). E3WS throws these out.
- Useful attributes per trace: `p_arrival_sample`, `s_arrival_sample`, `coda_end_sample`, `snr_db` (one value per channel), `source_magnitude`, `source_distance_km`, `trace_category`.

---

## 1. Side-by-side

| | Input to the model | Window | Cleaning | Scaling | Data used |
|---|---|---|---|---|---|
| **E3WS** (XGBoost) | 140 hand-made features from E, N, Z | 10 s, ending 0.5–4 s after P; live: 1 s steps | demean, detrend, 5% taper, 1–7 Hz bandpass, resample to 100 Hz, convert to acceleration | features are standardized (`StandardScaler`) | quakes M≥3, ≤200 km, ≤100 km deep from STEAD + Peru + Chile + Japan; 900,000 noise windows from the local station |
| **Kaelynn Rose** (CNN / LSTM) | Z only: 300×200 spectrogram image, or 300-point envelope | full 60 s; live: 10 s steps | 1–49.9 Hz bandpass (envelope only) | spectrogram colours clipped to −10…25 dB | 100,000 STEAD traces, about half noise |
| **LEQNet** (small EQTransformer) | E, N, Z waveform | full 60 s (6000×3) | none | per channel: subtract mean, divide by std | 50,000 quakes + 50,000 noise from STEAD; 80k train / 10k val / 10k test |
| **TFEQ** (transformer) | E, N, Z waveform | 2 s (paper); repo also has 4 s and 8 s versions | demean; paper adds 1–30 Hz bandpass | none in repo | STEAD + NIED (quakes over 0.04 g) + CrowdQuake MEMS sensors |
| **MCU-Quake** (tiny CNN) | Z only | 7 s, sliced from the P arrival | detrend only | divide by max of the 9 s after P | 65,065 train / 7,165 val from Utah; tested on 76,374 STEAD traces |
| **Ravishan et al.** (CNN on Pi 5) | E, N, Z waveform | 2 s around P or S, randomly shifted | remove response, demean, detrend, 1–20 Hz bandpass, resample to 50 Hz | not stated | 272,424 segments (51% noise) from New Zealand strong-motion |
| **Rehman et al.** (XGBoost / RF) | MFCCs from E, N, Z plus spectral distances | short window around P | not available (abstract only) | not available | STEAD, split by event |

---

## 2. E3WS: the one closest to your plan

[E3WS on GitHub](https://github.com/PabloELara/E3WS) · Lara et al., JGR 2023 · license CC BY 4.0

### Where the data is handled

| Step | File and lines |
|---|---|
| Cut noise from your own station's continuous data | [pb_FV_noise.py L117–190][e-noise] |
| Skip 60 s either side of every known quake | [pb_FV_noise.py L78–111][e-skip] |
| Quality checks: dead channel, wrong length | [pb_FV_noise.py L157–167][e-qc] |
| Clean one window and turn it into 140 numbers | [pb_utils_v16.py `st_FV` L20–194][e-fv] |
| Pick quake windows relative to P | [pb_save_DET_model.py L21–22, L90][e-tp] |
| Labels: noise 0, P 1, S 2 | [pb_save_DET_model.py L52–69][e-lab] |
| Drop traces where E, N and Z are identical | [pb_save_DET_model.py L104][e-enz] |
| XGBoost settings | [pb_save_DET_model.py L165–170][e-xgb] |
| Live loop: 10 s window every 1 s | [E3WS_rt.py L136–163][e-live] |
| Alarm rule | [E3WS_rt.py L186–191][e-trig] |
| Magnitude window: 7 s before P to 3+ s after | [E3WS_rt.py L216–224][e-mag] |

### How each window is parsed (`st_FV`)

1. Remove the mean, then the linear trend, then fade 5% at each end with a cosine taper ([L27–29][e-c1]). The taper stops the filter ringing at the window edges.
2. Bandpass **1–7 Hz**, 4 corners, zero-phase ([L31–34][e-c2]). Zero-phase means the filter runs forwards and backwards, so the P onset is not delayed. The magnitude models use 1–45 Hz instead.
3. Resample to 100 Hz if needed, demean again ([L36–39][e-c3]).
4. For their own station, remove the instrument response to get **acceleration** ([L42–51][e-c4]). The code comments say STEAD had already been converted beforehand, so STEAD windows skip this step.
5. Clean a second time: demean, detrend, taper, bandpass ([L54–57][e-c5]).
6. **Polarization** from all three axes together ([L60–73][e-pol]): the covariance matrix of E, N, Z gives eigenvalues. The largest one, its ratio to the other two (how "straight-line" the motion is), and the direction of motion make 5 features.
7. **Per channel**, 45 features each ([L75–191][e-ch]):
   - *Time:* peak energy, when it happens, energy centroid, spread, skewness and kurtosis in time, total energy.
   - *Envelope* (Hilbert): peak over mean, mean, std, skew, kurtosis, threshold crossings, two entropies.
   - Zero crossings per second.
   - *Spectrum* (Welch, 1024-point, 75% overlap): peak value, peak frequency, centroid, bandwidth, skew, kurtosis, mean, std, entropies, threshold crossings.
   - *Cepstrum:* 13 MFCCs from the whole window as one frame ([L104][e-mfcc]).
   - That gives 5 + 3 × 45 = **140**.

### Sample sizes and optimizations

- **Quake windows:** each earthquake gives **8 windows**, all 10 s long, ending 0.5, 1.0 … 4.0 s after P. P therefore always sits near the right edge, which is exactly what a live detector sees in the first seconds of shaking. Only events with M ≥ 3.0, distance ≤ 200 km and depth ≤ 100 km are used (from the feature file names, [L90][e-tp]). The repo ships these as precomputed feature files rather than the code that made them.
- **Noise windows:** 10 s windows sliding 1 s through **at least 10 days** of the station's own data, taking only stretches of 30 minutes or more. That yields **900,000** windows ([L25][e-n900]).
- **Classes are left unbalanced on purpose** (file name says `unbalanced`). With far more noise than quakes, the model is pushed toward fewer false alarms.
- **Alarm rule:** the average P probability of the **last 3 windows must be ≥ 0.80** ([L187][e-trig]). One loud window cannot trigger it.

**What to borrow:** the 8-windows-per-quake idea, training the noise class on your own sensor's data, the 1–7 Hz band (it skips the high-frequency rattle MEMS sensors pick up), the 3-in-a-row alarm rule, and dropping identical-channel traces. The polarization features are the ones that most need all three axes. In the script's test, a synthetic quake scored a linearity of about 24, against 0.65–0.77 for noise.

---

## 3. Kaelynn Rose: Earthquake_Detection

[GitHub](https://github.com/kaelynn-rose/Earthquake_Detection) · no license file (read and learn, don't copy)

### Where the data is handled

| Step | File and lines |
|---|---|
| Find every STEAD CSV and HDF5 under a folder | [data_preprocessing.py L163–174][k-paths] |
| Merge the CSVs, count classes | [data_preprocessing.py L176–196][k-meta] |
| Random 100k subsample, weighted so both classes are about equal | [data_preprocessing.py L198–221][k-sub] |
| Read each trace: `h5f.get(f'data/{trace_name}')` | [data_preprocessing.py L223–247][k-read] |
| Take Z only (`trace[:,2]`) and draw a spectrogram picture | [L43–76][k-spec], [L326–331][k-z] |
| Envelope for the LSTM | `notebooks/model_training_lstm.ipynb`, cell 12 |
| Train / val / test split | [training_utils.py L26–27][k-split] |
| Live API: resize the picture to 100×150, divide by 255 | [deployments/serving/proc.py L38–58][k-api] |
| Live stream: 60 s snapshot every 10 s | [live_model_predictions/fetch_live_data.py L48–51][k-live] |

### How each trace is parsed

- **Spectrogram path:** Z column → `matplotlib.specgram(NFFT=256)` with colours fixed to −10…25 dB/Hz → saved as a 3×2 inch PNG in memory → reloaded as a 200×300×3 pixel array ([L56][k-spec]). The model learns from a picture, not from numbers.
- **Envelope path:** 4th-order 1–49.9 Hz bandpass → Hilbert envelope → 2 s rolling mean → resample 6000 points to 300.
- **Sizes:** 100,000 traces; 10% test, then 10% of the rest for validation (81k / 9k / 10k as the code is now). The saved notebook output shows 20,000 test windows, so it was probably run with a 20% split.

### Things to watch

- **Two of the three axes are thrown away.** That loses the polarization information E3WS relies on.
- **The fixed dB colour scale only fits STEAD counts.** ADXL345 values in g would come out almost black. Keeping the spectrogram as numbers (`spectrogram_db` in the script) avoids the image round-trip and lets you choose the scaling.
- **The envelope function as written receives all three columns** (the `len(shape) > 2` check never fires for a 6000×3 trace), and pandas then refuses the 2-D array. I reproduced the error with scipy and pandas. The saved results must have come from an earlier version. The script's `envelope_300` takes one channel.
- **Late quakes are missed** (the author says so in the README). That's the "P arrives early" problem from section 0, and there is no shift augmentation to fix it.

---

## 4. LEQNet: the best example of augmentation

[GitHub](https://github.com/LEQNet/LEQNet) · built on EQTransformer's data code

### Where the data is handled

| Step | File and lines |
|---|---|
| Read a batch from HDF5, branch on `_EV` (quake) vs `_NO` (noise) names | [LEQNet_utils.py L320–342][l-read] |
| Normalize per channel (std or max) | [L159–174][l-norm] |
| Shift the quake to a random position | [L281–310][l-shift] |
| Add a second, smaller quake | [L255–279][l-event] |
| Add Gaussian noise at 1–15% of peak | [L220–231][l-noise] |
| Zero one or two channels | [L186–208][l-drop] |
| Zero a random stretch (gap) | [L210–218][l-gap] |
| Labels: detection box from P to S + 40% of S−P; P and S as Gaussian bumps (σ = 10 samples) | [L392–437][l-label] |
| Defaults: shift 99%, add event 60%, noise 30%, drop channel 50%, gap 20% | [trainer.py L34–59][l-def] |
| Random split by trace name | [trainer.py L435–470][l-split] |

### How each trace is parsed

- **Half of every batch is augmented and half is kept clean** ([L344–390][l-half]), so the model sees both the real distribution and harder versions.
- **Order for a quake:** shift → maybe add a second event → maybe add noise → maybe drop channels (then boost the others so total amplitude stays similar) → normalize. For noise traces: maybe drop channels → maybe add a gap → normalize.
- **Normalization:** subtract each channel's mean, then divide by its std. After this step STEAD counts and ADXL345 g values are both unit-free, which is the simplest bridge between them.
- **Sizes:** the training report ([X_report.txt][l-report]) shows 80,000 train and 10,000 validation (an 80/10/10 split), batch size 20, stopped early after epoch 5 of 10.

### Things to watch

- **The split is random by trace, not by earthquake.** STEAD often has the same quake recorded at many stations, so the same event can land in both training and test, which makes scores look better than they are. Rehman et al. split by event for this reason, and you should too.
- **The noise it adds is Gaussian.** A real ADXL345 window is better. That's what `add_sensor_noise` in the script does.

---

## 5. TFEQ: MEMS recordings plus STEAD

[GitHub](https://github.com/Amin-228/TFEQ-for-EQ_detection) · Sci Rep 2025 · no license file

**The STEAD and NIED loading code is not in the repo.** Searching every notebook and script found no STEAD or HDF5 reading. What's there is the pipeline for their own MEMS sensor files. That part is the most relevant to you anyway, because it's how a team handled cheap-sensor data in practice.

### Where the data is handled

| Step | File |
|---|---|
| Read a sensor CSV: first 3 columns (x, y, z in g), subtract each mean | `save_code/06_load_save_data.ipynb` cell 3 |
| Try a 35 Hz low-pass and check correlation with the raw signal | `save_code/filter_data.ipynb` cells 8–9 |
| **Auto-label** recordings: 8 spectrum features per axis → Random Forest | `save_code/04_assign_initLabel.ipynb` cells 2–6 |
| Cut 2 s windows sliding 1 s, starting 1 s before the biggest X sample | `save_code/data_process_by_crnn.ipynb` cell 3 |
| Split by recording **before** cutting windows | same notebook, cell 4 |
| Model input `[batch, time, 3]` | [windows_8/utils/TFEQ.py L22–31][t-model] |

### How each recording is parsed

- **No P picks for MEMS data, so they anchor on the peak.** The code finds the largest X value, starts 1 s before it, and slides 2 s windows by 1 s. That's cheap, but the peak is usually S, not P.
- **Labelling their own data:** per axis, they compute the variance, then a periodogram in dB after a 35 Hz low-pass, then the PSD's mean, std, IQR, outlier count, spread and max−min. These 24 numbers go to a Random Forest that sorts new recordings into quake or not, and a human checks plotted waveforms (sorted into True/False folders). This is a practical way to label weeks of your own logger data.
- **Splitting by recording before slicing** (cell 4) keeps windows from the same quake out of both train and test. That's the right way, and LEQNet doesn't do it.
- **From the paper:** STEAD and NIED records are only kept if acceleration exceeds 0.04 g, get a 1–30 Hz bandpass, and are cut into 2 s windows around P and S, split 70/30 per class.

---

## 6. MCU-Quake (paper only)

[Paper](https://www.nature.com/articles/s43247-025-02003-y) · code on [ScienceDB](https://doi.org/10.57760/sciencedb.10775), which this environment can't reach

- **Vertical channel only, raw, detrended**, resampled to 100 Hz. No filter, no instrument correction.
- **Scaling:** each sample is divided by the **maximum within the 9 s after the first P**.
- **Input:** a 7 s slice starting at P. Noise is the stretch before P.
- **Training data comes in groups of four:** a reference record, another record with the same label, one with a different label, and a noise slice. The model learns to place similar records close together.
- **Sizes:** 65,065 training and 7,165 validation samples from Utah. For testing, 76,374 STEAD traces were randomly selected.
- **On the device,** each second the latest slice goes through the model. That's the same sliding-window idea at a 1 s step, running on an ESP32-S3.

## 7. Ravishan et al. 2026 (paper only)

[Paper](https://www.nature.com/articles/s41598-026-42568-y) · code on request

- **Strong-motion (acceleration) records were chosen specifically to match what low-cost MEMS sensors record.** Each record is 90 s: 30 s before P and 60 s after.
- **STEAD's role is labelling.** STEAD-trained PhaseNet and EQTransformer pick P and S on the New Zealand data. Only P picks with confidence > 0.9 are kept, and they must agree within 1 s of the agency pick.
- **Cleaning:** remove response → demean → detrend → 1–20 Hz bandpass → resample to **50 Hz**.
- **Segments:** 2 s (100 samples) around P or S with a random shift. Noise segments come from the same record at least 2 s from any arrival, plus raw unfiltered noise with a little white noise added half the time.
- **Sizes:** 272,424 segments: 69,452 P, 64,068 S and 138,904 noise. Split randomly 70/15/15. A split by date was tried first and dropped, because quiet periods such as the COVID lockdown biased it.
- **Live:** 2 s windows with 70% overlap, which is about a new prediction every 0.6 s.

## 8. Rehman et al. 2026 (abstract only)

[Paper](https://link.springer.com/article/10.1007/s10950-026-10443-y)

- **Features:** MFCCs from E, N and Z in a short window around P, plus station attributes and "reference-based spectral distance" descriptors (how far a trace's spectrum is from reference spectra).
- **Split by event** (all stations' records of one quake go to the same side).
- **Models:** XGBoost, Random Forest and others, with SHAP used to show which features matter. This is the same family of features as E3WS's cepstral block.

---

## 9. What this means for your logger data

Your logger already produces `(n, 6000, 3)` windows in g ([read_logs.py `to_windows`](../prototype/logger/computer/read_logs.py)). Here's a recipe that takes the best idea from each project. The script function for each step is in brackets.

1. **Pick STEAD traces that match your sensor.** Start with `receiver_type == 'HN'` (accelerometers). Drop traces with identical channels [`read_stead`, `has_identical_channels`].
2. **Clean both sources the same way:** detrend, taper, 1–7 Hz bandpass for detection [`condition`].
3. **Remove units:** either normalize each channel by its std [`normalize`], or use features that are ratios and shapes [`feature_vector`]. Don't feed raw amplitudes from two different instruments to one model.
4. **Cut quake windows the E3WS way:** 10 s windows ending 0.5–4 s after P, 8 per quake [`windows_ending_after_p`]. This also fixes the "P is always early" bias.
5. **Build the noise class from your own sensor:** slide 10 s windows by 1 s through days of logger data [`sliding_windows`]. This is where your false-alarm reduction comes from. Keep a note of what was happening (people walking, trucks) so you can test on those times specifically.
6. **Make STEAD quakes look like your sensor:** add real ADXL345 noise at several SNRs [`add_sensor_noise`], shift quakes in time [`shift_event`], and occasionally drop an axis or add a gap [`drop_channels`, `add_gap`].
7. **Split by earthquake (`source_id`), not by trace.** For your own data, split by day.
8. **When live, require 3 windows in a row** before alarming [`persistent_trigger`].

Running `python stead_data_recipes.py` on a synthetic quake prints the shape at each stage. With `--stead merge.hdf5 merge.csv` it does the same on real STEAD, and with `--logs <folder>` on your logger files. All three modes were tested here, but on stand-in data only: a synthetic trace, a small STEAD-format HDF5 file I generated, and fake logger CSVs.

[e-noise]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/pb_FV_noise.py#L117-L190
[e-skip]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/pb_FV_noise.py#L78-L111
[e-qc]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/pb_FV_noise.py#L157-L167
[e-n900]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/pb_save_DET_model.py#L25
[e-fv]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/functions/pb_utils_v16.py#L20-L194
[e-c1]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/functions/pb_utils_v16.py#L27-L29
[e-c2]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/functions/pb_utils_v16.py#L31-L34
[e-c3]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/functions/pb_utils_v16.py#L36-L39
[e-c4]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/functions/pb_utils_v16.py#L42-L51
[e-c5]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/functions/pb_utils_v16.py#L54-L57
[e-pol]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/functions/pb_utils_v16.py#L60-L73
[e-ch]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/functions/pb_utils_v16.py#L75-L191
[e-mfcc]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/functions/pb_utils_v16.py#L104
[e-tp]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/pb_save_DET_model.py#L21-L22
[e-lab]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/pb_save_DET_model.py#L52-L69
[e-enz]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/pb_save_DET_model.py#L104
[e-xgb]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/models/DET/build_DET/pb_save_DET_model.py#L165-L170
[e-live]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/real_time/E3WS_rt.py#L136-L163
[e-trig]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/real_time/E3WS_rt.py#L186-L191
[e-mag]: https://github.com/PabloELara/E3WS/blob/cf927a5ea3f17d55d36997d6d81223e48dbfec76/real_time/E3WS_rt.py#L216-L224
[k-paths]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/earthquake_detection/data_preprocessing.py#L163-L174
[k-meta]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/earthquake_detection/data_preprocessing.py#L176-L196
[k-sub]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/earthquake_detection/data_preprocessing.py#L198-L221
[k-read]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/earthquake_detection/data_preprocessing.py#L223-L247
[k-spec]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/earthquake_detection/data_preprocessing.py#L43-L76
[k-z]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/earthquake_detection/data_preprocessing.py#L326-L331
[k-split]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/earthquake_detection/training_utils.py#L26-L27
[k-api]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/deployments/serving/proc.py#L38-L58
[k-live]: https://github.com/kaelynn-rose/Earthquake_Detection/blob/f73ea3170652319ad326ed10da9bc5b2fae6c129/live_model_predictions/fetch_live_data.py#L48-L51
[l-read]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/LEQNet_utils.py#L320-L342
[l-half]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/LEQNet_utils.py#L344-L390
[l-norm]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/LEQNet_utils.py#L159-L174
[l-shift]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/LEQNet_utils.py#L281-L310
[l-event]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/LEQNet_utils.py#L255-L279
[l-noise]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/LEQNet_utils.py#L220-L231
[l-drop]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/LEQNet_utils.py#L186-L208
[l-gap]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/LEQNet_utils.py#L210-L218
[l-label]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/LEQNet_utils.py#L392-L437
[l-def]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/trainer.py#L34-L59
[l-split]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet/core/trainer.py#L435-L470
[l-report]: https://github.com/LEQNet/LEQNet/blob/52671995f3f2c47d81ccc8a946ad11147da6fa61/LEQNet_test_trainer_outputs/X_report.txt
[t-model]: https://github.com/Amin-228/TFEQ-for-EQ_detection/blob/f9583662dd93d2e0c9694174bfb53fc89cb5ef0d/windows/windows_8/utils/TFEQ.py#L22-L31
