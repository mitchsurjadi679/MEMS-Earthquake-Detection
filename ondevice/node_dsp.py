"""node_dsp.py - the on-node detector's signal processing, in Python.

Everything here is written so the ESP32 can do exactly the same thing, sample by
sample, with no network and no server:

  1. band-pass filter each axis (1-7 Hz, two biquad sections)
  2. pick which windows of W seconds to check, in one of two modes:
       "trigger": a cheap STA/LTA trigger on the 3-axis energy starts a window (two-stage)
       "scan":    a window is checked every STEP_S seconds, no trigger needed
  3. turn each window into 15 numbers (features)
  4. a small XGBoost model scores the features; a score above the threshold is a detection

firmware/esp32_detector/node_dsp.h is the C copy of this file. Any change here must
be made there too; ondevice/test_parity.py checks that both give the same triggers,
features and scores.

Units: input is acceleration in g, 100 samples per second, columns x y z with z
vertical (the logger's layout; STEAD's E N Z works the same way).
"""

import numpy as np
from scipy import signal

FS = 100                 # Hz, same as STEAD and the ADXL345 logger
BAND = (1.0, 7.0)        # Hz, E3WS detects in 1-7 Hz
STA_S = 0.5              # short-term average length, s
LTA_S = 10.0             # long-term average length, s
TRIG_ON = 2.0            # STA/LTA ratio that starts a window ("trigger" mode)
TRIG_OFF = 1.2           # ratio must fall below this before the next trigger
STEP_S = 0.5             # "scan" mode: check a window this often
HOLDOFF_S = 5.0          # one alarm at most per 5 s (counting false alarms, sounding an alarm)
WARMUP_S = 15.0          # ignore triggers while the filters and LTA settle
LEAK = 0.995             # leaky integrators for velocity and displacement (about 2 s memory)
G_CM = 981.0             # 1 g in cm/s^2 (Pd is usually quoted in cm)
EPS = 1e-12

FEATURES = [
    "log_pga",          # peak 3-axis acceleration
    "log_rms_z",        # vertical shaking level
    "log_rms_h",        # horizontal shaking level
    "log_vh_ratio",     # vertical / horizontal energy; P-waves are mostly vertical
    "log_ratio_trig",   # STA/LTA at the trigger
    "log_ratio_max",    # highest STA/LTA in the window
    "log_snr",          # window energy over the pre-trigger level (LTA)
    "log_pd",           # peak vertical displacement, cm (Pd)
    "tau_c",            # dominant period from displacement and velocity, s
    "zcr_z",            # zero crossings of the vertical per second
    "kurt_z",           # peakiness; knocks are spiky, quakes less so
    "log_growth",       # energy in the second half over the first; quakes build up, knocks die away
    "peak_pos",         # where the peak falls in the window, 0 = start, 1 = end
    "frac_above_half",  # share of samples above half the peak amplitude; knocks are short
    "dom_freq",         # dominant frequency from the signal and its derivative, Hz
]
N_FEATURES = len(FEATURES)


def band_sos(fs=FS, band=BAND):
    """Two second-order sections: a 2nd-order high-pass then a 2nd-order low-pass."""
    hp = signal.butter(2, band[0], btype="highpass", fs=fs, output="sos")
    lp = signal.butter(2, band[1], btype="lowpass", fs=fs, output="sos")
    return np.vstack([hp, lp])


def stream(x, fs=FS):
    """Run the per-sample part of the detector over a whole recording.

    x: (n, 3) acceleration in g. Returns a dict of arrays, one value per sample.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - x[0]  # remove gravity and offsets at start-up, so the filters don't ring for seconds
    sos = band_sos(fs)
    bp = signal.sosfilt(sos, x, axis=0)
    cf = bp[:, 0] * bp[:, 0] + bp[:, 1] * bp[:, 1] + bp[:, 2] * bp[:, 2]
    ns, nl = STA_S * fs, LTA_S * fs
    sta = signal.lfilter([1.0 / ns], [1.0, -(1.0 - 1.0 / ns)], cf)
    lta = signal.lfilter([1.0 / nl], [1.0, -(1.0 - 1.0 / nl)], cf)
    ratio = sta / (lta + EPS)
    az = bp[:, 2] * G_CM
    vel = signal.lfilter([1.0 / fs], [1.0, -LEAK], az)
    disp = signal.lfilter([1.0 / fs], [1.0, -LEAK], vel)
    return dict(bp=bp, cf=cf, lta=lta, ratio=ratio, vel=vel, disp=disp)


def triggers(ratio, window_n, fs=FS):
    """Stage 1: STA/LTA trigger times (sample index of the first sample in each window).

    After a trigger the node collects window_n samples, then waits until the ratio
    drops below TRIG_OFF before it can trigger again. Same state machine as the C code.
    """
    on = np.flatnonzero(ratio >= TRIG_ON)
    off = np.flatnonzero(ratio < TRIG_OFF)
    out, i = [], int(WARMUP_S * fs)
    while True:
        k = np.searchsorted(on, i)
        if k >= len(on):
            break
        t0 = int(on[k])
        if t0 + window_n > len(ratio):
            break
        out.append(t0)
        k = np.searchsorted(off, t0 + window_n)
        if k >= len(off):
            break
        i = int(off[k])
    return np.array(out, dtype=np.int64)


def scan_starts(n_samples, window_n, fs=FS):
    """Scan mode: a window starts every STEP_S seconds once the filters have settled."""
    step = int(round(STEP_S * fs))
    return np.arange(int(WARMUP_S * fs), n_samples - window_n + 1, step, dtype=np.int64)


def window_features(s, t0, window_n, fs=FS):
    """The 15 features of the window that starts at sample t0."""
    a = s["bp"][t0:t0 + window_n]
    cf = s["cf"][t0:t0 + window_n]
    r = s["ratio"][t0:t0 + window_n]
    u = s["disp"][t0:t0 + window_n]
    v = s["vel"][t0:t0 + window_n]
    z = a[:, 2]
    h2 = a[:, 0] * a[:, 0] + a[:, 1] * a[:, 1]
    n = window_n

    peak_cf = cf.max()
    mz2 = np.mean(z * z)
    mh2 = np.mean(h2)
    half = n // 2
    dz = np.diff(z)
    f = np.empty(N_FEATURES)
    f[0] = np.log10(np.sqrt(peak_cf) + 1e-9)
    f[1] = np.log10(np.sqrt(mz2) + 1e-9)
    f[2] = np.log10(np.sqrt(mh2) + 1e-9)
    f[3] = np.log10((mz2 + EPS) / (0.5 * mh2 + EPS))
    f[4] = np.log10(r[0] + EPS)
    f[5] = np.log10(r.max() + EPS)
    f[6] = np.log10((np.mean(cf) + EPS) / (s["lta"][t0] + EPS))
    f[7] = np.log10(np.abs(u).max() + 1e-9)
    f[8] = min(2 * np.pi * np.sqrt(np.sum(u * u) / (np.sum(v * v) + 1e-20)), 10.0)
    f[9] = np.count_nonzero(z[:-1] * z[1:] < 0) * fs / n
    f[10] = np.mean(z ** 4) / (mz2 * mz2 + 1e-24)
    f[11] = np.log10((np.sum(cf[half:]) + EPS) / (np.sum(cf[:half]) + EPS))
    f[12] = int(np.argmax(cf)) / n
    f[13] = np.count_nonzero(cf >= 0.25 * peak_cf) / n
    f[14] = np.sqrt(np.mean(dz * dz)) / (2 * np.pi * np.sqrt(mz2) + 1e-20) * fs
    return f


def detect(x, window_s, model=None, mode="trigger", fs=FS):
    """Run the detector over a recording.

    Returns a list of dicts, one per checked window: start sample t0, decision sample
    (the last sample of the window, when the node knows), features, and the model's
    score if a model is given.
    """
    n_win = int(round(window_s * fs))
    s = stream(x, fs)
    starts = triggers(s["ratio"], n_win, fs) if mode == "trigger" else scan_starts(len(x), n_win, fs)
    out = []
    for t0 in starts:
        feats = window_features(s, t0, n_win, fs)
        out.append(dict(t0=int(t0), decide=int(t0 + n_win - 1), features=feats))
    if model is not None and out:
        p = model.predict_proba(np.array([o["features"] for o in out]))[:, 1]
        for o, pi in zip(out, p):
            o["score"] = float(pi)
    return out


def alarms(dets, thr, fs=FS):
    """Decision samples that sound an alarm: score >= thr, at most one per HOLDOFF_S."""
    out, last = [], -np.inf
    for d in dets:
        if d["score"] >= thr and d["decide"] - last >= HOLDOFF_S * fs:
            out.append(d["decide"])
            last = d["decide"]
    return out
