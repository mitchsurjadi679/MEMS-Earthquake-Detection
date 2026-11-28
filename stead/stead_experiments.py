#!/usr/bin/env python3
"""stead_experiments.py - fair, one-change-at-a-time tests for a STEAD + ADXL345 detector.

Companion to stead_training_approaches.md. It answers questions like "is the 1-7 Hz
band better than 1-20 Hz?", "does XGBoost beat a random forest or a stack of models?"
or "does mixing my own sensor noise into STEAD quakes cut false alarms?". Each run
changes one thing from a baseline and keeps everything else fixed, including the
test data.

Rules every comparison follows (SeisBench benchmark, Münchmeyer et al. 2022, plus
the pitfalls seen in the six projects):
  * split by earthquake (source_id) and by noise recording, never by window
  * the test streams are the same for every setting being compared
  * several seeds, reported as mean and spread
  * score the alarm as well as the window: false alarms per hour on your own noise,
    detection rate and delay on quakes

Run:
  python stead_experiments.py                        # synthetic stand-in data, every factor
  python stead_experiments.py --quick                # smaller and faster, for a first look
  python stead_experiments.py --only model,alarm     # some factors only
  python stead_experiments.py --grid normalize,noise_source   # every combination of two factors
  python stead_experiments.py --set model=rf --only augment   # change the baseline first
  python stead_experiments.py --stead merge.hdf5 merge.csv --logs ../prototype/logger/data
  python stead_experiments.py --list                 # print the factors and their levels
  python stead_experiments.py --selftest             # fast features == stead_data_recipes.py

Needs numpy, scipy, pandas, scikit-learn, xgboost (and h5py for --stead).
Results on the synthetic data only show that the bench works. They are not
evidence about real quakes or about your sensor.
"""

import argparse
import itertools
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import signal
from scipy.fft import dct

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stead_data_recipes as R  # noqa: E402

FS = R.FS

# ---------------------------------------------------------------------------
# 0. What can be varied
# ---------------------------------------------------------------------------

BASELINE = {
    "input": "features",       # what the model sees
    "feature_set": "e3ws",     # which feature groups (input=features only)
    "window_s": 10,            # window length in seconds
    "placement": "after_p",    # where training windows sit relative to P
    "band": "1-7",             # bandpass in Hz
    "taper": "both",           # cosine taper at both ends, start only, or none
    "normalize": "channel",    # per-window scaling before features
    "augment": "none",         # extra training quakes
    "noise_source": "both",    # which noise the "no quake" class is trained on
    "neg_ratio": 3,            # noise windows per quake window in training
    "balance": "weighted",     # how class imbalance is handled
    "model": "xgb",
    "hard_negatives": 0,       # rounds of adding the model's own false alarms back in
    "alarm": "3@0.8",          # mean of last k windows >= threshold
    "split": "event",          # what is kept together when splitting train/test
}

LEVELS = {
    "input": ["features", "spectrogram", "envelope"],
    "feature_set": ["e3ws", "e3ws+stalta", "unitfree", "-pol", "-energy", "-envelope",
                    "-zcr", "-psd", "-mfcc", "pol", "energy", "envelope", "psd", "mfcc", "stalta"],
    "window_s": [2, 4, 10],
    "placement": ["after_p", "p_anywhere", "p_start"],
    "band": ["1-7", "1-20", "2-15", "0.5-45"],
    "taper": ["both", "start", "none"],
    "normalize": ["none", "channel", "shared"],
    "augment": ["none", "sensor_noise", "drop_gap", "both"],
    "noise_source": ["stead", "own", "both"],
    "neg_ratio": [1, 3, 10],
    "balance": ["none", "weighted", "undersample"],
    "model": ["xgb", "rf", "logreg", "svm", "knn", "mlp", "stalta", "vote", "stack", "cascade"],
    "hard_negatives": [0, 1],
    "alarm": ["1@0.5", "1@0.8", "3@0.5", "3@0.8", "3@0.9", "5@0.8"],
    "split": ["event", "trace", "window"],
}

WHAT = {
    "input": "E3WS-style features vs Kaelynn Rose-style spectrogram / envelope inputs",
    "feature_set": "drop or keep one feature group at a time (E3WS has all of them)",
    "window_s": "TFEQ/Ravishan use 2 s, E3WS 10 s",
    "placement": "E3WS: end 0.5-4 s after P; LEQNet: P anywhere; TFEQ/Ravishan: start at P",
    "band": "E3WS detects in 1-7 Hz",
    "taper": "E3WS tapers both ends, which also dims the newest samples where the P onset is",
    "normalize": "LEQNet/EQTransformer divide each channel by its own std; 'shared' keeps axis ratios",
    "augment": "LEQNet: dead channels and gaps; 'sensor_noise': bury STEAD quakes in your own noise",
    "noise_source": "E3WS trains the noise class on the station's own noise",
    "neg_ratio": "how many noise windows per quake window the model sees",
    "balance": "LEQNet uses class weights 0.11/0.89; E3WS trains unbalanced",
    "model": "E3WS: XGBoost; Rehman: XGBoost/RF/SVM/kNN/ANN; 'stalta' is the classic trigger",
    "hard_negatives": "retrain once with the false alarms the model makes on training noise",
    "alarm": "E3WS: mean of last 3 windows >= 0.8",
    "split": "'trace' and 'window' leak information; they show how much a wrong split flatters a model",
}

# E3WS detector settings, models/DET/build_DET/pb_save_DET_model.py lines 165-170
# (commit cf927a5). E3WS uses 6000 trees; --trees sets how many are used here.
E3WS_XGB = dict(colsample_bytree=0.4603, gamma=0.0468, learning_rate=0.05, max_depth=4,
                min_child_weight=1.7817, reg_alpha=0.4640, reg_lambda=0.8571, subsample=0.8)

QUAKE_FAMILIES = ("quake", "adxl_quake")
KINDS = ["quiet", "footsteps", "truck", "door", "machine", "bump"]  # extended by --log-labels
SENSOR_NOISE_G = np.array([0.0043, 0.0043, 0.0060])  # roughly ADXL345 rms noise at 100 Hz, +-2 g
LSB_G = 0.0039                                        # ADXL345 step size, g per count
TEST_SNR_DB = (-5.0, 20.0)                            # SNR range for quakes buried in sensor noise


# ---------------------------------------------------------------------------
# 1. Fast features: the same maths as stead_data_recipes.feature_vector,
#    for thousands of windows at once (n, samples, 3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureKey:
    input: str
    window_s: float
    band: str
    normalize: str
    taper: str


def feature_key(cfg):
    return FeatureKey(cfg["input"], float(cfg["window_s"]), cfg["band"], cfg["normalize"], cfg["taper"])


def condition_batch(X, band="1-7", taper="both", fs=FS):
    """R.condition for a stack of windows. taper='start' leaves the newest half untouched."""
    X = signal.detrend(X, axis=1, type="linear")
    n = X.shape[1]
    if taper != "none":
        win = signal.windows.tukey(n, alpha=0.1)  # 5% each end, as in R.condition
        if taper == "start":
            win[n // 2:] = 1.0
        X = X * win[None, :, None]
    if band != "none":
        lo, hi = map(float, band.split("-"))
        sos = signal.butter(4, [lo, min(hi, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
        X = signal.sosfiltfilt(sos, X, axis=1)
    return X


def normalize_batch(X, mode):
    """'channel' = R.normalize (each axis to unit std); 'shared' = one scale for all three axes."""
    if mode == "none":
        return X
    X = X - X.mean(axis=1, keepdims=True)
    if mode == "channel":
        s = X.std(axis=1, keepdims=True)
    elif mode == "shared":
        s = X.std(axis=(1, 2), keepdims=True)
    else:
        raise ValueError(f"unknown normalize mode {mode}")
    return X / np.where(s == 0, 1, s)


def _moments_b(w, v):
    total = w.sum(-1) + 1e-20
    c = (w * v).sum(-1) / total
    d = v[None, :] - c[:, None]
    bw = np.sqrt((d ** 2 * w).sum(-1) / total) + 1e-20
    sk = (d ** 3 * w).sum(-1) / (total * bw ** 3)
    ku = np.sqrt((d ** 4 * w).sum(-1) / (total * bw ** 4))
    return c, bw, np.sign(sk) * np.sqrt(np.abs(sk)), ku


def _entropy_b(v, bins):
    """Histogram entropy of each row, like R._entropy (np.histogram with `bins` bins)."""
    lo, hi = v.min(-1, keepdims=True), v.max(-1, keepdims=True)
    span = np.where(hi > lo, hi - lo, 1.0)
    idx = np.clip(((v - lo) / span * bins).astype(int), 0, bins - 1)
    m, k = v.shape
    counts = np.bincount((idx + bins * np.arange(m)[:, None]).ravel(), minlength=m * bins)
    p = counts.reshape(m, bins) / k
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log2(p), 0.0).sum(-1)


_MEL_CACHE = {}


def _mel_matrix(n, fs=FS, n_filters=26, fmin=1.0):
    key = (n, fs, n_filters, fmin)
    if key not in _MEL_CACHE:
        freqs = np.fft.rfftfreq(n, 1 / fs)
        mel = lambda f: 2595 * np.log10(1 + f / 700)
        inv = lambda m: 700 * (10 ** (m / 2595) - 1)
        edges = inv(np.linspace(mel(fmin), mel(fs / 2), n_filters + 2))
        fb = np.empty((n_filters, len(freqs)))
        for i in range(n_filters):
            lo, mid, hi = edges[i:i + 3]
            up = np.clip((freqs - lo) / (mid - lo), 0, None)
            down = np.clip((hi - freqs) / (hi - mid), 0, None)
            fb[i] = np.minimum(up, down).clip(0, 1)
        _MEL_CACHE[key] = fb
    return _MEL_CACHE[key]


def channel_features_batch(C, fs=FS):
    """R.channel_features for many single-channel windows C (m, samples)."""
    m, n = C.shape
    t = np.arange(n) / fs
    energy = C ** 2
    env = np.abs(signal.hilbert(C, axis=-1))
    env_n = env / (env.max(-1, keepdims=True) + 1e-20)
    nper = min(1024, n)
    f, psd = signal.welch(C, fs, window="hann", nperseg=nper, noverlap=nper * 3 // 4,
                          detrend=False, axis=-1)
    out = {}
    tc, tbw, tsk, tku = _moments_b(energy, t)
    out.update(energy_max=energy.max(-1), energy_argmax_s=t[energy.argmax(-1)],
               energy_centroid_s=tc, energy_spread_s=tbw, energy_skew=tsk,
               energy_kurt=tku, energy_total=energy.sum(-1))
    out.update(env_max_over_mean=env.max(-1) / (env.mean(-1) + 1e-20), env_mean=env.mean(-1),
               env_std=env.std(-1), env_frac_above_80pct=(env_n >= 0.8).mean(-1),
               env_entropy=_entropy_b(env, 200))
    out["zero_cross_per_s"] = ((C[:, :-1] * C[:, 1:]) < 0).sum(-1) / (n / fs)
    fc, fbw, fsk, fku = _moments_b(psd, f)
    out.update(psd_max=psd.max(-1), psd_peak_hz=f[psd.argmax(-1)], psd_centroid_hz=fc,
               psd_spread_hz=fbw, psd_skew=fsk, psd_kurt=fku, psd_mean=psd.mean(-1),
               psd_std=psd.std(-1), psd_entropy=_entropy_b(psd, 50))
    spec = np.abs(np.fft.rfft(C * np.hamming(n), axis=-1)) ** 2 / n
    mf = dct(np.log(spec @ _mel_matrix(n, fs).T + 1e-20), type=2, norm="ortho", axis=-1)[:, :13]
    for i in range(13):
        out[f"mfcc{i}"] = mf[:, i]
    return out


def polarization_batch(X):
    """R.polarization_features for many windows."""
    Xc = X - X.mean(axis=1, keepdims=True)
    cov = np.einsum("nti,ntj->nij", Xc, Xc) / (X.shape[1] - 1)
    w, v = np.linalg.eigh(cov)  # ascending, like the argsort in R
    main = v[:, :, -1]
    sgn = np.sign(main[:, 2])
    main = main * np.where(sgn == 0, 1, sgn)[:, None]
    return {"pol_lambda_max": w[:, -1], "pol_linearity": w[:, -1] / (w[:, 0] + w[:, 1] + 1e-20),
            "pol_vec_E": main[:, 0], "pol_vec_N": main[:, 1], "pol_vec_Z": main[:, 2]}


def stalta_batch(Xc, fs=FS):
    """The classic trigger as one number: the largest short-term / long-term energy ratio.

    STA is 1/20 of the window, LTA the half window just before it, so a 10 s window
    uses 0.5 s / 5 s. Returned as log10.
    """
    e = (Xc ** 2).sum(-1)
    n = e.shape[1]
    ns, nl = max(n // 20, 2), n // 2
    cs = np.concatenate([np.zeros((len(e), 1)), np.cumsum(e, axis=1)], axis=1)
    t = np.arange(nl + ns, n + 1)
    sta = (cs[:, t] - cs[:, t - ns]) / ns
    lta = (cs[:, t - ns] - cs[:, t - ns - nl]) / nl
    return np.log10((sta / (lta + 1e-30)).max(axis=1) + 1e-20)


def spectrogram_batch(Xc, fs=FS, nper=64, fmax=25.0, tbins=8):
    """Kaelynn Rose's CNN input kept as numbers: log power per axis, 0-25 Hz, pooled to 8 time steps."""
    f, _, S = signal.spectrogram(np.moveaxis(Xc, 1, 2), fs=fs, nperseg=nper, noverlap=nper // 2, axis=-1)
    S = np.log10(S[:, :, f <= fmax] + 1e-30)  # (n, 3, freqs, times)
    parts = np.array_split(np.arange(S.shape[-1]), min(tbins, S.shape[-1]))
    P = np.stack([S[..., p].mean(-1) for p in parts], axis=-1)
    return {f"spec_{ch}_f{fi}_t{ti}": P[:, ci, fi, ti]
            for ci, ch in enumerate("ENZ") for fi in range(P.shape[2]) for ti in range(P.shape[3])}


def envelope_batch(Xc, fs=FS, step_s=0.1):
    """Kaelynn Rose's LSTM input idea: Hilbert envelope per axis, 10 values per second, log units."""
    env = np.abs(signal.hilbert(Xc, axis=1))
    k = int(step_s * fs)
    m = env.shape[1] // k
    E = np.log10(env[:, :m * k].reshape(len(env), m, k, 3).mean(2) + 1e-30)
    return {f"envl_{ch}_{i}": E[:, i, ci] for ci, ch in enumerate("ENZ") for i in range(m)}


def featurize(X, fk, fs=FS):
    """(n, samples, 3) raw windows -> (n, k) matrix and column names for one FeatureKey.

    A `stalta_max` column is always added at the end so the STA/LTA and cascade
    models can use it; the feature-set selection decides whether other models see it.
    """
    Xc = normalize_batch(condition_batch(X, fk.band, fk.taper, fs), fk.normalize)
    if fk.input == "features":
        cols = polarization_batch(Xc)
        for i, ch in enumerate("ENZ"):
            for k, v in channel_features_batch(Xc[:, :, i], fs).items():
                cols[f"{ch}_{k}"] = v
    elif fk.input == "spectrogram":
        cols = spectrogram_batch(Xc, fs)
    elif fk.input == "envelope":
        cols = envelope_batch(Xc, fs)
    else:
        raise ValueError(f"unknown input {fk.input}")
    cols["stalta_max"] = stalta_batch(Xc, fs)
    names = list(cols)
    F = np.column_stack([cols[k] for k in names])
    return np.nan_to_num(F, nan=0.0, posinf=1e30, neginf=-1e30), names


def extract(xs, index, fk, chunk=1024):
    """Features for windows given as (array number, end sample) pairs."""
    w = int(round(fk.window_s * FS))
    parts, names = [], None
    for a in range(0, len(index), chunk):
        X = np.stack([xs[r][e - w:e] for r, e in index[a:a + chunk]]).astype(np.float64)
        F, names = featurize(X, fk)
        parts.append(F)
    return np.concatenate(parts), names


FEATURE_GROUPS = (("pol", "pol_"), ("energy", "energy_"), ("envelope", "env_"), ("zcr", "zero_cross"),
                  ("psd", "psd_"), ("mfcc", "mfcc"), ("stalta", "stalta"))
# Features whose value scales with the units (counts vs g). mfcc1-12 do not: a unit
# change only shifts log energies, which lands in mfcc0.
AMPLITUDE_FEATURES = {"pol_lambda_max", "energy_max", "energy_total", "env_mean", "env_std",
                      "psd_max", "psd_mean", "psd_std", "mfcc0"}


def feature_group(name):
    base = name[2:] if name[:2] in ("E_", "N_", "Z_") else name
    for g, prefix in FEATURE_GROUPS:
        if base.startswith(prefix):
            return g, base
    return "other", base


def select_columns(names, cfg):
    """Column numbers the model sees, from cfg['input'] and cfg['feature_set']."""
    groups = [feature_group(n) for n in names]
    if cfg["input"] != "features":
        return [i for i, (g, _) in enumerate(groups) if g != "stalta"]
    fs = cfg["feature_set"]
    e3ws = {g for g, _ in FEATURE_GROUPS} - {"stalta"}
    if fs == "e3ws":
        keep = e3ws
    elif fs == "e3ws+stalta":
        keep = e3ws | {"stalta"}
    elif fs == "unitfree":
        return [i for i, (g, b) in enumerate(groups) if g in e3ws and b not in AMPLITUDE_FEATURES]
    elif fs.startswith("-"):
        keep = e3ws - {fs[1:]}
    else:
        keep = {fs}
    return [i for i, (g, _) in enumerate(groups) if g in keep]


# ---------------------------------------------------------------------------
# 2. Data: records are whole traces or streams; windows are cut later
# ---------------------------------------------------------------------------

@dataclass
class Record:
    x: np.ndarray            # (n, 3) float, columns E N Z (logger: x y z)
    family: str              # 'quake', 'stead_noise', 'own_noise' or 'adxl_quake'
    group: str               # kept together by the split: event, station or logger chunk
    p: int = -1              # P sample (quakes)
    kind: np.ndarray = None  # own noise: per-sample index into KINDS
    meta: dict = field(default_factory=dict)


def _band_noise(rng, n, lo, hi, fs=FS):
    sos = signal.butter(2, [lo, min(hi, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfilt(sos, rng.normal(size=n))
    return y / (y.std() + 1e-20)


def _add_burst(x, start, f0, decay_s, amp, axes, fs=FS):
    """Add a damped sine (a knock, a footstep, a slammed door) to x in place."""
    m = int(min(len(x) - start, 6 * decay_s * fs + 1))
    if m <= 0 or start < 0:
        return
    t = np.arange(m) / fs
    axes = np.asarray(axes, float)
    axes = axes / (np.abs(axes).max() + 1e-20)
    x[start:start + m] += (amp * np.sin(2 * np.pi * f0 * t) * np.exp(-t / decay_s))[:, None] * axes[None, :]


def _synthetic_quake(rng, ev, dist_km, n=6000, fs=FS):
    """One station's noise-free 3-axis record of an event, arbitrary physical units."""
    p = int(rng.uniform(4, 11) * fs)  # STEAD's early-P habit
    s = min(p + int(dist_km * 0.12 * fs), n - fs)  # S-P time for Vp 6, Vs 3.5 km/s
    amp = 10 ** (0.9 * (ev["mag"] - 3) - 1.3 * np.log10(dist_km / 10))
    t = np.arange(n) / fs
    inc, az = np.radians(rng.uniform(10, 40)), rng.uniform(0, 2 * np.pi)
    p_dir = np.array([np.sin(inc) * np.cos(az), np.sin(inc) * np.sin(az), np.cos(inc)])
    s_dir = np.array([-np.sin(az), np.cos(az), 0.2 * rng.normal()])
    x = np.zeros((n, 3))
    for onset, a, f0, tau, d in ((p, amp * ev["p_ratio"], ev["fp"], ev["tau"], p_dir),
                                 (s, amp, ev["fp"] * 0.6, ev["tau"] * 1.5, s_dir)):
        tt = np.clip(t - onset / fs, 0, None)
        env = (t >= onset / fs) * (1 - np.exp(-tt / 0.15)) * np.exp(-tt / tau)
        wave = a * env * _band_noise(rng, n, f0 * 0.6, f0 * 1.6)
        x += wave[:, None] * (d / np.linalg.norm(d))[None, :]
    return x, p


def _stead_background(rng, n, level):
    """Seismometer-like noise: white floor, microseism, cultural hum, sometimes a transient."""
    x = level * rng.normal(size=(n, 3))
    micro, cult = rng.uniform(2, 10), rng.uniform(0.2, 1.0)
    for i in range(3):
        x[:, i] += level * (micro * _band_noise(rng, n, 0.1, 0.5) + cult * _band_noise(rng, n, 2, 20))
    if rng.uniform() < 0.3:
        _add_burst(x, int(rng.uniform(0, n - 200)), rng.uniform(5, 20), rng.uniform(0.2, 1.0),
                   level * rng.uniform(3, 20), rng.normal(size=3))
    return x


def _snr_db(x, p, fs=FS):
    """Z-channel 1-20 Hz: std of 3 s after P over std of 3 s before P, in dB."""
    sos = signal.butter(4, [1, 20], btype="bandpass", fs=fs, output="sos")
    z = signal.sosfiltfilt(sos, x[:, 2])
    a = max(p - 3 * fs, 0)
    return float(20 * np.log10(z[p:p + 3 * fs].std() / (z[a:p].std() + 1e-20) + 1e-20))


def _disturbance(rng, x, t0, kind, fs=FS):
    """Add one everyday disturbance (in g) to an ADXL345 stream; return its length in samples."""
    n = len(x)
    if kind == "footsteps":  # 1.6-2.2 steps per second, sharp 12-30 Hz knocks, mostly vertical
        dur = int(rng.uniform(4, 15) * fs)
        step = int(fs / rng.uniform(1.6, 2.2))
        amp = rng.uniform(0.005, 0.04)
        axes = np.array([0.3, 0.3, 1.0]) * rng.uniform(0.5, 1.5, 3)
        for s0 in range(t0, min(t0 + dur, n), step):
            ramp = np.sin(np.pi * (s0 - t0) / dur)  # walker comes closer, then leaves
            _add_burst(x, s0, rng.uniform(12, 30), rng.uniform(0.03, 0.08), amp * ramp, axes)
    elif kind == "truck":  # emergent 4-15 Hz rumble, overlaps the quake band
        dur = int(rng.uniform(10, 40) * fs)
        m = min(dur, n - t0)
        env = np.sin(np.pi * np.arange(m) / dur) ** 2
        amp = rng.uniform(0.003, 0.02)
        for i, w in enumerate((1.0, 0.8, 0.6)):
            x[t0:t0 + m, i] += amp * w * env * _band_noise(rng, m, 4, 15)
    elif kind == "door":  # one hard impulse with ringing
        dur = int(rng.uniform(1, 2) * fs)
        _add_burst(x, t0, rng.uniform(8, 40), rng.uniform(0.1, 0.4), rng.uniform(0.02, 0.3), rng.normal(size=3))
    elif kind == "machine":  # steady 15-30 Hz hum with a harmonic
        dur = int(rng.uniform(20, 90) * fs)
        m = min(dur, n - t0)
        f0, tt = rng.uniform(15, 30), np.arange(m) / fs
        wob = 1 + 0.3 * np.sin(2 * np.pi * tt / rng.uniform(3, 10))
        sig = rng.uniform(0.002, 0.01) * wob * (np.sin(2 * np.pi * f0 * tt) + 0.4 * np.sin(4 * np.pi * f0 * tt + 1))
        x[t0:t0 + m] += sig[:, None] * rng.normal(size=3)[None, :]
    elif kind == "bump":  # the desk is knocked: a small tilt step plus ringing
        dur = fs
        axis = int(rng.integers(3))
        off = rng.uniform(0.005, 0.05) * rng.choice([-1, 1])
        x[t0:, axis] += off
        _add_burst(x, t0, rng.uniform(10, 20), 0.1, abs(off) * 2, np.eye(3)[axis])
    return dur


def synthetic_own_stream(rng, minutes, fs=FS):
    """A desk-mounted ADXL345 in g: sensor noise, gravity on z, 1-LSB steps, everyday disturbances."""
    n = int(minutes * 60 * fs)
    x = rng.normal(size=(n, 3)) * SENSOR_NOISE_G
    x[:, 2] += 1.0
    kind = np.zeros(n, np.uint8)
    t = int(rng.uniform(5, 30) * fs)
    while t < n:
        k = rng.choice(["footsteps", "truck", "door", "machine", "bump"], p=[0.35, 0.2, 0.2, 0.15, 0.1])
        dur = _disturbance(rng, x, t, k)
        kind[t:t + dur] = KINDS.index(k)
        t += dur + int((rng.exponential(30) + 1) * fs)
    return np.round(x / LSB_G) * LSB_G, kind


def synthetic_quakes(rng, n_events, stations=2):
    recs = []
    for e in range(n_events):
        mag = min(2 + rng.exponential(0.8), 6.0)  # many small, few large, like a real catalogue
        ev = dict(mag=mag, fp=np.clip(12 * 10 ** (-0.2 * (mag - 2)), 2, 12) * rng.uniform(0.8, 1.25),
                  tau=1 + 1.2 * (mag - 2), p_ratio=rng.uniform(0.2, 0.5))
        for _ in range(stations):
            for _try in range(30):  # STEAD only keeps arrivals someone could pick
                dist = 10 ** rng.uniform(np.log10(5), np.log10(150))
                q, p = _synthetic_quake(rng, ev, dist)
                x = q + _stead_background(rng, len(q), 10 ** rng.uniform(-2.3, -0.7))
                snr = _snr_db(x, p)
                if snr >= 3:
                    break
            gain = 10 ** rng.uniform(3, 6)  # counts per unit, different for every station
            recs.append(Record(x * gain, "quake", f"ev{e}", p=p,
                               meta=dict(mag=mag, dist_km=dist, snr_db=snr, receiver_type="synthetic")))
    return recs


def synthetic_stead_noise(rng, n, n_stations=40):
    gains = 10 ** rng.uniform(3, 6, n_stations)
    recs = []
    for i in range(n):
        st = int(rng.integers(n_stations))
        x = _stead_background(rng, 6000, 10 ** rng.uniform(-2.3, -0.7)) * gains[st]
        recs.append(Record(x, "stead_noise", f"sta{st}", meta=dict(receiver_type="synthetic")))
    return recs


def synthetic_own_noise(rng, streams, minutes):
    recs = []
    for i in range(streams):
        x, kind = synthetic_own_stream(rng, minutes)
        recs.append(Record(x, "own_noise", f"stream{i}", kind=kind))
    return recs


def _parse_snr(v):
    if isinstance(v, str):
        v = np.array(v.strip("[]").split(), dtype=float)
    v = np.atleast_1d(np.asarray(v, dtype=float))
    return float(np.nanmean(v)) if v.size else np.nan


def load_stead(hdf5_path, csv_path, n_quake, n_noise, query=None, noise_query=None, seed=0):
    """Quake and noise records from STEAD. Quakes are grouped by source_id, noise by station."""
    import h5py

    df = pd.read_csv(csv_path, low_memory=False)
    quakes = df[df["trace_category"].str.startswith("earthquake")]
    if query:
        quakes = quakes.query(query)
    noise = df[df["trace_category"] == "noise"]
    if noise_query:
        noise = noise.query(noise_query)
    quakes = quakes.sample(min(n_quake, len(quakes)), random_state=seed)
    noise = noise.sample(min(n_noise, len(noise)), random_state=seed)
    recs, dropped = [], 0
    with h5py.File(hdf5_path, "r") as f:
        for _, row in pd.concat([quakes, noise]).iterrows():
            ds = f.get("data/" + str(row["trace_name"]))
            if ds is None:
                continue
            x = np.array(ds, dtype=np.float64)
            meta = dict(receiver_type=row.get("receiver_type", "?"))
            if row["trace_category"] == "noise":
                if R.has_identical_channels(x):
                    dropped += 1
                    continue
                recs.append(Record(x, "stead_noise", str(row.get("receiver_code", row["trace_name"])), meta=meta))
            else:
                p = row.get("p_arrival_sample")
                if pd.isna(p):
                    continue
                meta.update(mag=row.get("source_magnitude", np.nan), dist_km=row.get("source_distance_km", np.nan),
                            snr_db=_parse_snr(row.get("snr_db", np.nan)))
                recs.append(Record(x, "quake", str(row.get("source_id", row["trace_name"])), p=int(p), meta=meta))
    print(f"STEAD: {sum(r.family == 'quake' for r in recs)} quake and "
          f"{sum(r.family == 'stead_noise' for r in recs)} noise traces "
          f"({dropped} noise traces with copied channels dropped)")
    return recs


def load_logs(log_dir, chunk_min=10, labels_csv=None, max_hours=None):
    """Own-sensor noise from the logger, cut into chunks of up to chunk_min minutes.

    Each chunk is its own split group, so neighbouring seconds never end up on both
    sides of the split. labels_csv (optional) has columns start_utc, end_utc, kind,
    e.g. "2026-10-01 12:00:05, 2026-10-01 12:00:20, footsteps", and lets the results
    say which activity set off each false alarm.
    """
    sys.path.insert(0, os.path.join(HERE, "..", "prototype", "logger", "computer"))
    from read_logs import load

    df = load(log_dir)
    code = np.zeros(len(df), np.uint8)
    if labels_csv:
        lab = pd.read_csv(labels_csv, skipinitialspace=True)
        for _, row in lab.iterrows():
            k = str(row["kind"]).strip()
            if k not in KINDS:
                KINDS.append(k)
            inside = (df["time_utc"] >= pd.Timestamp(row["start_utc"], tz="UTC")) & \
                     (df["time_utc"] <= pd.Timestamp(row["end_utc"], tz="UTC"))
            code[inside.to_numpy()] = KINDS.index(k)
    else:
        KINDS.append("unlabelled")
        code[:] = KINDS.index("unlabelled")
    recs, n = [], int(chunk_min * 60 * FS)
    for seg, idx in df.groupby("segment").indices.items():
        a = df[["x_g", "y_g", "z_g"]].to_numpy()[idx]
        for i in range(0, len(a), n):
            if len(a) - i < 2 * 60 * FS:  # skip scraps under 2 minutes
                continue
            recs.append(Record(a[i:i + n].astype(np.float64), "own_noise", f"log{seg}_{i // n}",
                               kind=code[idx][i:i + n]))
    if max_hours:
        keep = int(max_hours * 3600 * FS / n) + 1
        recs = recs[:keep]
    hours = sum(len(r.x) for r in recs) / FS / 3600
    print(f"logger: {len(recs)} chunks, {hours:.2f} h")
    return recs


def ensure_lead(rec, lead_s=16.0, fs=FS):
    """Pad the start of a quake trace with its own pre-P noise so windows can end before P.

    STEAD's P picks sit 4-11 s into the trace, too early for a 10 s window that ends
    before P. The pre-P stretch is mirrored back and forth (no copied P energy).
    """
    need = int(lead_s * fs) - rec.p
    if need <= 0:
        return rec
    seg = rec.x[:max(rec.p - fs // 2, fs)]
    reps = int(np.ceil(need / len(seg)))
    filler = np.concatenate([seg[::-1] if i % 2 == 0 else seg for i in range(reps)][::-1])[-need:]
    rec.x = np.concatenate([filler, rec.x])
    rec.p += need
    return rec


def bury_in_sensor_noise(quake, p, noise, snr_db, lsb=LSB_G, fs=FS):
    """A STEAD quake as your sensor might record it.

    The quake (all 3 axes scaled together, so axis ratios survive) is sized so its
    first 3 s after P are snr_db above the noise, added to a real or synthetic
    stretch of own-sensor noise in g, then rounded to the sensor's step.
    """
    q = quake - quake.mean(axis=0)
    nz = noise[:len(q)]
    scale = (nz - nz.mean(axis=0)).std() * 10 ** (snr_db / 20) / (q[p:p + 3 * fs].std() + 1e-30)
    out = nz + scale * q
    return np.round(out / lsb) * lsb if lsb else out


# ---------------------------------------------------------------------------
# 3. Windows
# ---------------------------------------------------------------------------

QUAKE_STREAM_ENDS = np.arange(-4.5, 10.6, 1.0)  # window end times relative to P, seconds


def window_kind(rec, a, b, fs=FS):
    if rec.kind is None:
        return rec.family
    counts = np.bincount(rec.kind[a:b], minlength=len(KINDS))
    if counts[1:].max(initial=0) >= fs // 2:  # at least 0.5 s of some disturbance
        return KINDS[1 + int(counts[1:].argmax())]
    return "quiet"


def stream_index(recs, w, step=FS):
    """Every window a live detector would see, stepping 1 s.

    Quake records: 16 windows ending 4.5 s before to 10.5 s after P. Label 1 if the
    window ends 0.5-4.5 s after P (the first seconds that matter for a warning),
    0 before P, -1 (left out of window scores) later in the quake.
    Noise records: every window, label 0.
    """
    rows = []
    for i, r in enumerate(recs):
        if r.family in QUAKE_FAMILIES:
            for d in QUAKE_STREAM_ENDS:
                end = r.p + int(round(d * FS))
                if end - w >= 0 and end <= len(r.x):
                    lab = 1 if 0.5 <= d <= 4.5 else (0 if d < 0 else -1)
                    rows.append((i, end, d, lab, "pre_p" if d < 0 else "quake"))
        else:
            for end in range(w, len(r.x) + 1, step):
                rows.append((i, end, np.nan, 0, window_kind(r, end - w, end)))
    return pd.DataFrame(rows, columns=["rec", "end", "t_after_p", "label", "kind"])


def placement_ends(rec, w, placement, rng, fs=FS):
    """8 training windows per quake, placed the way one of the projects does it."""
    if placement == "after_p":  # E3WS: end 0.5, 1.0, ... 4.0 s after P
        ends = rec.p + (np.arange(0.5, 4.01, 0.5) * fs).astype(int)
    elif placement == "p_anywhere":  # LEQNet-style random shift: P 5-95% into the window
        ends = rec.p + ((1 - rng.uniform(0.05, 0.95, 8)) * w).astype(int)
    elif placement == "p_start":  # TFEQ/Ravishan phase segments: start 0-0.5 s before P
        ends = rec.p - (rng.uniform(0, 0.5, 8) * fs).astype(int) + w
    else:
        raise ValueError(placement)
    return [int(min(max(e, w), len(rec.x))) for e in ends]


# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------

def build_estimator(name, seed, trees, cv=None):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from xgboost import XGBClassifier

    if name in ("xgb", "cascade"):
        return XGBClassifier(n_estimators=trees, **E3WS_XGB, random_state=seed, n_jobs=-1,
                             tree_method="hist", verbosity=0)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    if name in ("logreg", "stalta"):
        return LogisticRegression(max_iter=3000)
    if name == "svm":
        return CalibratedClassifierCV(SVC(C=3.0, gamma="scale", random_state=seed), ensemble=False)
    if name == "knn":
        return KNeighborsClassifier(15, weights="distance")
    if name == "mlp":
        return MLPClassifier((64, 32), alpha=1e-3, early_stopping=True, max_iter=500, random_state=seed)
    if name == "vote":  # average of three different model types
        return VotingClassifier([(m, build_estimator(m, seed, trees)) for m in ("xgb", "rf", "logreg")],
                                voting="soft")
    if name == "stack":  # E3WS stacks models for magnitude; here for detection
        return StackingClassifier([(m, build_estimator(m, seed, trees)) for m in ("xgb", "rf", "mlp")],
                                  final_estimator=LogisticRegression(), cv=cv, stack_method="predict_proba")
    raise ValueError(f"unknown model {name}")


class Detector:
    """Scales the chosen columns, fits one model, returns P(quake).

    'stalta' fits a logistic curve to the STA/LTA column alone (the classic trigger).
    'cascade' is a two-stage design: STA/LTA must pass a low bar (kept by 95% of
    training quake windows) before XGBoost is asked at all.
    """

    def __init__(self, name, seed, trees, cols, stalta_col):
        self.name, self.seed, self.trees = name, seed, trees
        self.cols = [stalta_col] if name == "stalta" else cols
        self.stalta_col = stalta_col
        self.note = ""

    def fit(self, F, y, w=None, groups=None):
        from sklearn.model_selection import GroupKFold
        from sklearn.preprocessing import StandardScaler

        X = F[:, self.cols]
        self.scaler = StandardScaler().fit(X)
        X = self.scaler.transform(X)
        cv = None
        if self.name == "stack":
            cv = list(GroupKFold(n_splits=4).split(X, y, groups))  # no event in two folds
        self.est = build_estimator(self.name, self.seed, self.trees, cv)
        try:
            self.est.fit(X, y, sample_weight=w)
        except TypeError:
            self.est.fit(X, y)
            if w is not None and np.ptp(w) > 0:
                self.note = f"{self.name} ignores sample weights (balance=weighted acts like none)"
        if self.name == "cascade":
            self.gate = np.quantile(F[y == 1, self.stalta_col], 0.05)
        return self

    def proba(self, F):
        p = self.est.predict_proba(self.scaler.transform(F[:, self.cols]))[:, 1]
        if self.name == "cascade":
            p = p * (F[:, self.stalta_col] >= self.gate)
        return p


# ---------------------------------------------------------------------------
# 5. Scoring
# ---------------------------------------------------------------------------

def window_scores(y, p, thr=0.5):
    from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                                 precision_score, recall_score, roc_auc_score)
    yhat = p >= thr
    both = len(np.unique(y)) == 2
    return dict(precision=precision_score(y, yhat, zero_division=0), recall=recall_score(y, yhat, zero_division=0),
                f1=f1_score(y, yhat, zero_division=0), mcc=matthews_corrcoef(y, yhat),
                roc_auc=roc_auc_score(y, p) if both else np.nan,
                pr_auc=average_precision_score(y, p) if both else np.nan)


def alarm_states(meta, p, k, thr):
    """Run the alarm rule per record. Returns (alarm on, alarm starts here)."""
    on, start = np.zeros(len(p), bool), np.zeros(len(p), bool)
    for _, idx in meta.groupby("rkey", sort=False).indices.items():
        idx = idx[np.argsort(meta["end"].to_numpy()[idx])]
        a = R.persistent_trigger(p[idx], k, thr)
        on[idx] = a
        start[idx] = a & ~np.r_[False, a[:-1]]
    return on, start


def _bin(v, edges, fmt="{:g}"):
    labels = [f"<{fmt.format(edges[1])}"] + \
             [f"{fmt.format(a)}-{fmt.format(b)}" for a, b in zip(edges[1:-2], edges[2:-1])] + \
             [f">={fmt.format(edges[-2])}"]
    return pd.cut(v, edges, labels=labels, right=False)  # ordered categories keep <10 before 10-20


def score(meta, p, alarm, episodes):
    """Headline numbers plus per-situation slices for one trained model on the test streams."""
    k, thr = alarm.split("@")
    k, thr = int(k), float(thr)
    head, slices = {}, []
    m = meta["label"].to_numpy() >= 0
    head.update(window_scores(meta["label"].to_numpy()[m], p[m]))
    for fam, name in (("quake", "recall_stead"), ("adxl_quake", "recall_adxl")):
        sel = (meta["family"] == fam).to_numpy() & (meta["label"].to_numpy() == 1)
        head[name] = float((p[sel] >= 0.5).mean()) if sel.any() else np.nan

    alarm, onset = alarm_states(meta, p, k, thr)
    meta = meta.assign(alarm=alarm, onset=onset)
    # quakes: detected if the alarm is on at any window ending 0-10.5 s after P
    q = meta[meta["family"].isin(QUAKE_FAMILIES)]
    after = q[(q["t_after_p"] >= 0) & q["alarm"]].groupby("rkey")["t_after_p"].min()
    per = q.groupby("rkey").agg(family=("family", "first"), snr=("snr_db", "first"),
                                mag=("mag", "first"), rtype=("receiver_type", "first"))
    per["delay"] = after.reindex(per.index)
    per["det"] = per["delay"].notna()
    for fam, name in (("quake", "stead"), ("adxl_quake", "adxl")):
        pf = per[per["family"] == fam]
        head[f"det_{name}"] = float(pf["det"].mean()) if len(pf) else np.nan
        head[f"delay_{name}_s"] = float(pf["delay"].median()) if pf["det"].any() else np.nan
    pre = q[(q["t_after_p"] < 0)]
    head["pre_p_alarms_per_quake"] = float(pre["onset"].sum() / max(pre["rkey"].nunique(), 1))

    # noise: false alarms per hour of stream (1 window = 1 s)
    for fam, name in (("own_noise", "fa_per_h_own"), ("stead_noise", "fa_per_h_stead")):
        sel = meta["family"] == fam
        head[name] = float(meta.loc[sel, "onset"].sum() / (sel.sum() / 3600)) if sel.any() else np.nan

    # slices: where does a setting help or hurt?
    pq = per[per["family"] == "quake"]
    for col, edges, name in (("snr", [-np.inf, 10, 20, 30, np.inf], "detected, STEAD quakes by SNR dB"),
                             ("mag", [-np.inf, 3, 4, np.inf], "detected, STEAD quakes by magnitude")):
        pv = pq[pq[col].notna()]
        for b, g in pv.groupby(_bin(pv[col], edges), observed=True):
            slices.append((name, b, g["det"].mean(), len(g)))
    if pq["rtype"].nunique() > 1:
        for b, g in pq.groupby("rtype"):
            slices.append(("detected, STEAD quakes by sensor type", b, g["det"].mean(), len(g)))
    pa = per[per["family"] == "adxl_quake"]
    for b, g in pa.groupby(_bin(pa["snr"], [-np.inf, 0, 5, 10, np.inf]), observed=True):
        slices.append(("detected, quakes in your sensor noise by SNR dB", b, g["det"].mean(), len(g)))
    noise = meta[meta["family"].isin(["own_noise", "stead_noise"])]
    for kind, g in noise.groupby("kind"):
        n_on = g["onset"].sum()
        if kind in episodes and kind not in ("quiet", "unlabelled"):
            slices.append(("false alarms per 100 episodes", kind, 100 * n_on / max(episodes[kind], 1), episodes[kind]))
        else:
            slices.append(("false alarms per hour", kind, n_on / (len(g) / 3600), round(len(g) / 3600, 2)))
    return head, slices


# ---------------------------------------------------------------------------
# 6. The bench: caches features so each setting only pays for what it changes
# ---------------------------------------------------------------------------

class Bench:
    def __init__(self, recs, trees=500, test_frac=0.3):
        self.recs = recs
        self.trees, self.test_frac = trees, test_frac
        self.rec_meta = pd.DataFrame([dict(family=r.family, group=r.group, **{
            k: r.meta.get(k, np.nan) for k in ("mag", "dist_km", "snr_db", "receiver_type")}) for r in recs])
        self.rec_meta["trace_unit"] = [f"q{i}" if r.family == "quake" else r.group for i, r in enumerate(recs)]
        self._streams, self._placed, self._seed, self._preds = {}, {}, {}, {}

    # --- test/train split ---------------------------------------------------
    def split(self, seed, how):
        """Hold out test_frac of the earthquakes, of the STEAD noise stations and of the logger chunks."""
        key = (seed, how)
        if key not in self._seed:
            unit = self.rec_meta["group"] if how == "event" else self.rec_meta["trace_unit"]
            rng = np.random.default_rng(seed)
            test = set()
            for fam in ("quake", "stead_noise", "own_noise"):
                units = sorted(set(unit[self.rec_meta["family"] == fam]))
                rng.shuffle(units)
                test |= set(units[:max(1, round(self.test_frac * len(units)))])
            self._seed[key] = (unit.to_numpy(), test)
        return self._seed[key]

    def _meta(self, idx, rec_meta, rkey_prefix=""):
        meta = idx.join(rec_meta, on="rec")
        meta["rkey"] = rkey_prefix + meta["rec"].astype(str)
        return meta

    # --- stream windows for every record (do not depend on the seed) ---------
    def streams(self, fk):
        if fk not in self._streams:
            t = time.time()
            idx = stream_index(self.recs, int(fk.window_s * FS))
            F, names = extract([r.x for r in self.recs], list(zip(idx["rec"], idx["end"])), fk)
            self._streams[fk] = (F, names, self._meta(idx, self.rec_meta))
            print(f"    features for {len(idx)} stream windows ({fk.input}, {fk.window_s:g} s, "
                  f"{fk.band} Hz, {fk.normalize}, taper {fk.taper}): {time.time() - t:.0f} s")
        return self._streams[fk]

    def placed(self, fk, placement):
        key = (fk, placement)
        if key not in self._placed:
            rng = np.random.default_rng(12345)
            w = int(fk.window_s * FS)
            idx = [(i, e) for i, r in enumerate(self.recs) if r.family == "quake"
                   for e in placement_ends(r, w, placement, rng)]
            F, _ = extract([r.x for r in self.recs], idx, fk)
            self._placed[key] = (F, np.array([i for i, _ in idx]))
        return self._placed[key]

    # --- things that depend on the split ------------------------------------
    def adxl_records(self, seed, how):
        """Test quakes buried in test-side own-sensor noise (never seen in training)."""
        key = ("adxl", seed, how)
        if key not in self._seed:
            unit, test = self.split(seed, how)
            rng = np.random.default_rng(seed + 777)
            noise = [r for i, r in enumerate(self.recs) if r.family == "own_noise" and unit[i] in test]
            out, src = [], []
            for i, r in enumerate(self.recs):
                if r.family != "quake" or unit[i] not in test or not noise:
                    continue
                nz = noise[int(rng.integers(len(noise)))].x
                nz = _noise_stretch(nz, len(r.x), rng)
                snr = rng.uniform(*TEST_SNR_DB)
                out.append(Record(bury_in_sensor_noise(r.x, r.p, nz, snr), "adxl_quake", r.group, p=r.p,
                                  meta=dict(r.meta, snr_db=snr, receiver_type="adxl345-sim")))
                src.append(i)
            self._seed[key] = (out, src)
        return self._seed[key]

    def adxl_streams(self, fk, seed, how):
        key = ("adxl_f", fk, seed, how)
        if key not in self._seed:
            recs, src = self.adxl_records(seed, how)
            if not recs:
                self._seed[key] = None
            else:
                idx = stream_index(recs, int(fk.window_s * FS))
                F, _ = extract([r.x for r in recs], list(zip(idx["rec"], idx["end"])), fk)
                rm = pd.DataFrame([dict(family=r.family, group=r.group, **{
                    k: r.meta.get(k, np.nan) for k in ("mag", "dist_km", "snr_db", "receiver_type")}) for r in recs])
                self._seed[key] = (F, self._meta(idx, rm, "a"))
        return self._seed[key]

    def augmented(self, fk, placement, augment, seed, how):
        """Extra training quake windows, built only from training quakes and training noise."""
        key = ("aug", fk, placement, augment, seed, how)
        if key not in self._seed:
            unit, test = self.split(seed, how)
            rng = np.random.default_rng(seed + 99)
            w = int(fk.window_s * FS)
            noise = [r for i, r in enumerate(self.recs) if r.family == "own_noise" and unit[i] not in test]
            xs, idx, src = [], [], []
            for i, r in enumerate(self.recs):
                if r.family != "quake" or unit[i] in test:
                    continue
                if augment in ("sensor_noise", "both") and noise:
                    nz = _noise_stretch(noise[int(rng.integers(len(noise)))].x, len(r.x), rng)
                    xs.append(bury_in_sensor_noise(r.x, r.p, nz, rng.uniform(*TEST_SNR_DB)))
                    idx += [(len(xs) - 1, e) for e in placement_ends(r, w, placement, rng)]
                    src += [i] * 8
                if augment in ("drop_gap", "both"):
                    xs.append(R.add_gap(R.drop_channels(r.x, rng, rate=0.5), rng, rate=0.5))
                    idx += [(len(xs) - 1, e) for e in placement_ends(r, w, placement, rng)]
                    src += [i] * 8
            self._seed[key] = (extract(xs, idx, fk)[0], np.array(src)) if idx else None
        return self._seed[key]

    # --- one trained model --------------------------------------------------
    def predictions(self, cfg, seed):
        """Train with cfg and return (test meta, P(quake), notes). Cached without the alarm rule."""
        key = (tuple(sorted((k, v) for k, v in cfg.items() if k != "alarm")), seed)
        if key in self._preds:
            return self._preds[key]
        fk, how = feature_key(cfg), ("event" if cfg["split"] == "event" else "trace")
        unit, test = self.split(seed, how)
        rng = np.random.default_rng(seed)
        S_F, names, S_meta = self.streams(fk)
        P_F, P_rec = self.placed(fk, cfg["placement"])
        s_unit = unit[S_meta["rec"].to_numpy()]
        s_test = np.isin(s_unit, list(test))
        p_test = np.isin(unit[P_rec], list(test))

        # positives: placed windows of training quakes (+ augmented copies)
        pos = [P_F[~p_test]]
        pos_units = [unit[P_rec][~p_test]]
        if cfg["augment"] != "none":
            A = self.augmented(fk, cfg["placement"], cfg["augment"], seed, how)
            if A is not None:
                pos.append(A[0])
                pos_units.append(unit[A[1]])  # copies stay in their source quake's group
        if cfg["split"] == "window":  # leak: most test-quake windows also go into training
            leak = p_test & (rng.uniform(size=len(p_test)) < 0.7)
            pos.append(P_F[leak])
            pos_units.append(unit[P_rec][leak])
        Xp, up = np.concatenate(pos), np.concatenate(pos_units)

        # negatives: noise windows from the allowed sources, split equally between them
        fams = {"stead": ["stead_noise"], "own": ["own_noise"], "both": ["stead_noise", "own_noise"]}[cfg["noise_source"]]
        budget = int(cfg["neg_ratio"]) * len(Xp)
        neg_rows, pool_rows = [], []
        for fam in fams:
            ok = (S_meta["family"] == fam).to_numpy()
            avail = np.flatnonzero(ok & ~s_test)
            if cfg["split"] == "window":
                leak = np.flatnonzero(ok & s_test)
                avail = np.concatenate([avail, leak[rng.uniform(size=len(leak)) < 0.7]])
            take = rng.permutation(avail)[:budget // len(fams)]
            neg_rows.append(take)
            pool_rows.append(np.setdiff1d(avail, take))
        neg_rows, pool_rows = np.concatenate(neg_rows), np.concatenate(pool_rows)

        cols = select_columns(names, cfg)
        stalta_col = names.index("stalta_max")
        notes = []

        def fit(neg):
            X = np.concatenate([Xp, S_F[neg]])
            y = np.r_[np.ones(len(Xp)), np.zeros(len(neg))].astype(int)
            g = np.r_[up, s_unit[neg]]
            w = None
            if cfg["balance"] == "weighted":
                w = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
            elif cfg["balance"] == "undersample":
                keep = np.r_[np.flatnonzero(y == 1), rng.permutation(np.flatnonzero(y == 0))[:y.sum()]] \
                    if (y == 0).sum() > y.sum() else np.arange(len(y))
                X, y, g = X[keep], y[keep], g[keep]
            det = Detector(cfg["model"], seed, self.trees, cols, stalta_col).fit(X, y, w, g)
            if det.note:
                notes.append(det.note)
            return det, len(y), int(y.sum())

        t = time.time()
        det, n_train, n_pos = fit(neg_rows)
        for _ in range(int(cfg["hard_negatives"])):
            # the model's own false alarms on unused training noise, added back as "noise"
            if len(pool_rows) == 0:
                break
            ps = det.proba(S_F[pool_rows])
            hard = pool_rows[ps >= 0.5][:len(Xp)]
            notes.append(f"hard negatives added: {len(hard)}")
            neg_rows = np.concatenate([neg_rows, hard])
            pool_rows = np.setdiff1d(pool_rows, hard)
            det, n_train, n_pos = fit(neg_rows)
        fit_s = time.time() - t

        # test: the same stream windows for every setting with the same split
        T_F, T_meta = S_F[s_test], S_meta[s_test]
        ad = self.adxl_streams(fk, seed, how)
        if ad is not None:
            T_F, T_meta = np.concatenate([T_F, ad[0]]), pd.concat([T_meta, ad[1]], ignore_index=True)
        p = det.proba(T_F)
        out = (T_meta.reset_index(drop=True), p, dict(fit_s=fit_s, n_train=n_train, n_train_quake=n_pos,
                                                      n_features=len(det.cols), notes="; ".join(notes)))
        self._preds[key] = out
        return out

    def episodes(self, seed, how):
        """How many separate disturbances of each kind the test streams contain."""
        unit, test = self.split(seed, how)
        c = {}
        for i, r in enumerate(self.recs):
            if r.kind is None or unit[i] not in test:
                continue
            starts = np.flatnonzero(np.diff(np.r_[-1, r.kind.astype(int)]) != 0)
            for s in starts:
                k = KINDS[r.kind[s]]
                c[k] = c.get(k, 0) + 1
        return c

    def run(self, cfg, seed):
        meta, p, info = self.predictions(cfg, seed)
        how = "event" if cfg["split"] == "event" else "trace"
        head, slices = score(meta, p, cfg["alarm"], self.episodes(seed, how))
        head.update(info)
        return head, slices


def _noise_stretch(nz, n, rng):
    """A random n-sample stretch of a noise record (tiled if the record is shorter)."""
    if len(nz) < n:
        nz = np.concatenate([nz] * int(np.ceil(n / len(nz)) + 1))
    a = int(rng.integers(0, len(nz) - n + 1))
    return nz[a:a + n]


# ---------------------------------------------------------------------------
# 7. Experiment plans and reports
# ---------------------------------------------------------------------------

def plan(baseline, only=None, grid=None):
    """(factor, level, cfg) for one-factor-at-a-time runs, or every combination for --grid."""
    if grid:
        names = grid.split(",")
        for combo in itertools.product(*(LEVELS[n] for n in names)):
            cfg = dict(baseline, **dict(zip(names, combo)))
            yield " x ".join(names), " / ".join(map(str, combo)), cfg
        return
    for factor in (only.split(",") if only else LEVELS):
        for level in LEVELS[factor]:
            yield factor, str(level), dict(baseline, **{factor: level})


HEADLINE = [("mcc", "MCC", "{:.3f}"), ("pr_auc", "PR-AUC", "{:.3f}"), ("recall_stead", "win recall STEAD", "{:.2f}"),
            ("recall_adxl", "win recall in your noise", "{:.2f}"), ("det_stead", "detected STEAD", "{:.2f}"),
            ("det_adxl", "detected in your noise", "{:.2f}"), ("delay_stead_s", "delay s", "{:.1f}"),
            ("fa_per_h_own", "false alarms/h your noise", "{:.1f}"), ("fa_per_h_stead", "false alarms/h STEAD noise", "{:.1f}"),
            ("fit_s", "train s", "{:.1f}")]


SHORT = {"detected, STEAD quakes by SNR dB": "STEAD SNR", "detected, STEAD quakes by magnitude": "M",
         "detected, STEAD quakes by sensor type": "sensor", "detected, quakes in your sensor noise by SNR dB":
         "your-noise SNR", "false alarms per 100 episodes": "per 100", "false alarms per hour": "per h"}


def _pm(series, fmt):
    s = series.dropna()
    if s.empty:
        return "-"
    return fmt.format(s.mean()) + (f" ± {fmt.format(s.std())}" if len(s) > 1 else "")


def write_report(res, sl, path, header, baseline):
    lines = [header, ""]
    for factor, rf in res.groupby("factor", sort=False):
        f0 = factor.split(" x ")[0]
        lines += [f"## {factor}", "", f"_{WHAT.get(f0, '')}_" if f0 in WHAT else "", ""]
        lines.append("| level | " + " | ".join(h for _, h, _ in HEADLINE) + " |")
        lines.append("|---" * (len(HEADLINE) + 1) + "|")
        for level, rl in rf.groupby("level", sort=False):
            mark = " (baseline)" if " x " not in factor and str(baseline.get(factor)) == level else ""
            lines.append(f"| {level}{mark} | " + " | ".join(_pm(rl[c], fmt) for c, _, fmt in HEADLINE) + " |")
        notes = sorted({n for n in rf["notes"] if n})
        if notes:
            lines += ["", "Notes: " + "; ".join(notes)]
        sf = sl[sl["factor"] == factor]
        for title, is_fa in (("Share of quakes detected, by situation", False),
                             ("False alarms by noise type (per hour, or per 100 episodes of a disturbance)", True)):
            part = sf[sf["slice_type"].str.startswith("false") == is_fa]
            if part.empty:
                continue
            piv = part.groupby(["level", "slice_type", "slice"], sort=False)["value"].mean().unstack(["slice_type", "slice"])
            piv = piv.reindex(list(rf["level"].unique()))
            cols = list(piv.columns)
            if is_fa:  # per-hour columns first, then disturbances in a fixed order
                order = {k: i for i, k in enumerate(KINDS)}
                cols = sorted(cols, key=lambda c: (c[0] != "false alarms per hour", order.get(c[1], -1), c[1]))
                piv = piv[cols]
            lines += ["", f"{title}, mean over seeds:", "",
                      "| level | " + " | ".join(f"{SHORT[t]} {s}" for t, s in cols) + " |",
                      "|---" * (len(cols) + 1) + "|"]
            for level, row in piv.iterrows():
                lines.append(f"| {level} | " + " | ".join("-" if pd.isna(v) else f"{v:.2f}" for v in row) + " |")
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def selftest(seed=0):
    """The fast batch features must match stead_data_recipes.feature_vector."""
    rng = np.random.default_rng(seed)
    X = np.stack([R.synthetic_trace(rng)[a:a + 1000] for a in (0, 1200, 1400, 2000)]).astype(np.float64)
    fk = FeatureKey("features", 10.0, "1-7", "none", "both")
    F, names = featurize(X, fk)
    worst = {}
    for i in range(len(X)):
        ref = R.feature_vector(X[i])
        for k, v in ref.items():
            got = F[i, names.index(k)]
            err = abs(got - v) / (abs(v) + 1e-9)
            worst[k] = max(worst.get(k, 0), err)
    bad = {k: v for k, v in worst.items() if v > 1e-6}
    print(f"selftest: {len(worst)} features compared on {len(X)} windows; "
          f"largest relative difference {max(worst.values()):.2e}")
    if bad:
        print("  differ by more than 1e-6:", ", ".join(f"{k} ({v:.1e})" for k, v in sorted(bad.items())))
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stead", nargs=2, metavar=("HDF5", "CSV"), help="real STEAD files")
    ap.add_argument("--stead-query", default=None,
                    help="pandas filter on the quake rows, e.g. \"receiver_type == 'HN' and source_distance_km < 100\"")
    ap.add_argument("--noise-query", default=None, help="pandas filter on the noise rows, e.g. \"receiver_type == 'HN'\"")
    ap.add_argument("--n-quake", type=int, default=3000, help="STEAD quake traces to load")
    ap.add_argument("--n-noise", type=int, default=2000, help="STEAD noise traces to load")
    ap.add_argument("--logs", help="logger data folder (own-sensor noise)")
    ap.add_argument("--log-labels", help="CSV start_utc,end_utc,kind marking footsteps, doors, ... in the logs")
    ap.add_argument("--max-log-hours", type=float, default=None)
    ap.add_argument("--only", help="comma-separated factors to vary (default: all)")
    ap.add_argument("--grid", help="two or more factors to cross, e.g. normalize,noise_source")
    ap.add_argument("--set", action="append", default=[], metavar="FACTOR=LEVEL", help="change the baseline")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--trees", type=int, default=500, help="XGBoost trees (E3WS uses 6000)")
    ap.add_argument("--quick", action="store_true", help="small synthetic data, 2 seeds, 200 trees")
    ap.add_argument("--out", default="experiment_results")
    ap.add_argument("--list", action="store_true", help="print factors and levels, then stop")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.list:
        for k, v in LEVELS.items():
            print(f"{k:15s} baseline {BASELINE[k]!s:10s} levels {', '.join(map(str, v))}\n{'':15s} {WHAT[k]}")
        return
    if a.selftest:
        sys.exit(0 if selftest() else 1)

    base = dict(BASELINE)
    for s in a.set:
        k, v = s.split("=", 1)
        if k not in LEVELS:
            sys.exit(f"unknown factor {k}; see --list")
        base[k] = type(BASELINE[k])(v) if not isinstance(BASELINE[k], str) else v
    if a.quick:
        a.seeds, a.trees = min(a.seeds, 2), min(a.trees, 200)

    rng = np.random.default_rng(2026)
    sources = []
    if a.stead:
        recs = load_stead(*a.stead, a.n_quake, a.n_noise, a.stead_query, a.noise_query)
        sources.append("STEAD (real)")
    else:
        ne, nn = (60, 80) if a.quick else (150, 200)
        recs = synthetic_quakes(rng, ne) + synthetic_stead_noise(rng, nn)
        sources.append("STEAD stand-in (synthetic)")
    if a.logs:
        recs += load_logs(a.logs, labels_csv=a.log_labels, max_hours=a.max_log_hours)
        sources.append("logger (real)")
    else:
        ns, mins = (8, 5) if a.quick else (16, 10)
        recs += synthetic_own_noise(rng, ns, mins)
        sources.append("own-sensor stand-in (synthetic)")
    recs = [ensure_lead(r) if r.family == "quake" else r for r in recs]
    synthetic = not (a.stead and a.logs)

    bench = Bench(recs, trees=a.trees)
    os.makedirs(a.out, exist_ok=True)
    runs = list(plan(base, a.only, a.grid))
    print(f"{len(runs)} settings x {a.seeds} seeds; data: {', '.join(sources)}")
    rows, srows = [], []
    t0 = time.time()
    for j, (factor, level, cfg) in enumerate(runs):
        for seed in range(a.seeds):
            head, slices = bench.run(cfg, seed)
            rows.append(dict(factor=factor, level=level, seed=seed, **head, **{f"cfg_{k}": v for k, v in cfg.items()}))
            srows += [dict(factor=factor, level=level, seed=seed, slice_type=t, slice=s, value=v, n=n)
                      for t, s, v, n in slices]
        r = pd.DataFrame(rows[-a.seeds:])
        print(f"[{j + 1}/{len(runs)}] {factor}={level}: MCC {r['mcc'].mean():.3f}, "
              f"detected {r['det_stead'].mean():.2f}/{r['det_adxl'].mean():.2f}, "
              f"false alarms/h own {r['fa_per_h_own'].mean():.1f} ({time.time() - t0:.0f} s)")
    res, sl = pd.DataFrame(rows), pd.DataFrame(srows)
    res.to_csv(os.path.join(a.out, "results.csv"), index=False)
    sl.to_csv(os.path.join(a.out, "slices.csv"), index=False)
    n_q = sum(r.family == "quake" for r in recs)
    hours_own = sum(len(r.x) for r in recs if r.family == "own_noise") / FS / 3600
    header = "\n".join([
        "# Experiment results", "",
        ("> **Synthetic stand-in data** (at least partly). These numbers only show the bench runs end to end. "
         "They say nothing about real quakes or your sensor." if synthetic else "> Real STEAD and logger files."), "",
        f"Data: {', '.join(sources)}. {n_q} quake traces, "
        f"{sum(r.family == 'stead_noise' for r in recs)} STEAD noise traces, {hours_own:.1f} h of own-sensor noise. "
        f"30% of earthquakes, noise stations and logger chunks held out; {a.seeds} seed{'s' if a.seeds != 1 else ''}"
        f"{' (mean ± std)' if a.seeds > 1 else ''}.", "",
        "Baseline: " + ", ".join(f"{k}={v}" for k, v in base.items()), "",
        "Columns: MCC and PR-AUC are window scores on the held-out streams (quake windows = 0.5-4.5 s after P). "
        "'win recall' is the share of those quake windows scored >= 0.5. 'detected' = an alarm starts within "
        "10.5 s after P under the alarm rule. 'your noise' quakes are held-out STEAD quakes buried in held-out "
        f"own-sensor noise at {TEST_SNR_DB[0]:g} to {TEST_SNR_DB[1]:g} dB. False alarms/h count alarm starts on noise streams.",
    ])
    write_report(res, sl, os.path.join(a.out, "summary.md"), header, base)
    print(f"wrote {a.out}/summary.md, results.csv, slices.csv ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
