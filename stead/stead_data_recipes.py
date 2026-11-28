"""How six STEAD projects slice and prepare waveform data, rewritten from scratch.

Companion to stead_data_handling.md (same folder). Nothing here is copied from the
projects; each function is an independent re-implementation of one idea, and its
docstring names the project and file the idea comes from, so you can compare.

Every function works on one window shaped like STEAD: a numpy array (n_samples, 3)
with columns E, N, Z (your logger's x, y, z) at 100 Hz.

Run it:
    python stead_data_recipes.py                          # demo on a synthetic quake
    python stead_data_recipes.py --stead merge.hdf5 merge.csv   # demo on real STEAD
    python stead_data_recipes.py --logs /path/to/logger/data    # demo on your own logs

Needs: numpy, scipy, pandas, h5py (only for --stead).
"""

import argparse
import sys

import numpy as np
import pandas as pd
from scipy import signal
from scipy.fft import dct

FS = 100  # Hz, STEAD and the ADXL345 logger both use 100 Hz


# ---------------------------------------------------------------------------
# 1. Reading STEAD
# ---------------------------------------------------------------------------

def read_stead(hdf5_path, csv_path, query=None, n=None, seed=0):
    """Yield (trace_name, data, attrs) from STEAD, filtering on the CSV first.

    Same idea as the STEAD README example and Kaelynn Rose's
    data_preprocessing.py `_read_h5py_files`: the CSV holds the metadata, so you
    pick rows there and only read the matching waveforms from the HDF5 file.
    Unlike that code, the HDF5 file is opened once, not once per chunk per trace.

    data:  float32 array (6000, 3), columns E, N, Z, raw instrument counts
    attrs: dict, e.g. p_arrival_sample, s_arrival_sample, coda_end_sample,
           snr_db, trace_category ('earthquake_local' or 'noise'), source_magnitude
    query: pandas query string, e.g. "trace_category == 'noise'" or
           "source_magnitude >= 3 and source_distance_km <= 100"
    """
    import h5py

    df = pd.read_csv(csv_path, low_memory=False)
    if query:
        df = df.query(query)
    if n is not None and n < len(df):
        df = df.sample(n, random_state=seed)
    with h5py.File(hdf5_path, "r") as f:
        for name in df["trace_name"]:
            ds = f.get("data/" + str(name))
            if ds is None:
                continue
            yield name, np.array(ds, dtype=np.float32), dict(ds.attrs)


def has_identical_channels(x):
    """True when E, N and Z are the same signal.

    STEAD copies the vertical channel into E and N for single-channel stations
    (under 4% of the noise traces). E3WS drops these
    (pb_save_DET_model.py line 104, 'ENZ_different'); you should too, or the model
    learns that 'three identical axes' means noise.
    """
    return np.allclose(x[:, 0], x[:, 1]) and np.allclose(x[:, 1], x[:, 2])


# ---------------------------------------------------------------------------
# 2. Cleaning one window
# ---------------------------------------------------------------------------

def condition(x, fs=FS, fmin=1.0, fmax=7.0, taper=0.05, order=4):
    """Demean, remove linear trend, taper the ends, zero-phase bandpass.

    The E3WS recipe (pb_utils_v16.py `st_FV`, lines 27-34 and 54-57), done with
    scipy instead of ObsPy. E3WS uses 1-7 Hz for detection and 1-45 Hz for
    magnitude. Filtering forwards and backwards (sosfiltfilt) means the P-wave
    onset is not delayed by the filter.
    """
    x = signal.detrend(x, axis=0, type="linear")  # also removes the mean
    win = signal.windows.tukey(len(x), alpha=2 * taper)[:, None]
    x = x * win
    hi = min(fmax, 0.45 * fs)
    sos = signal.butter(order, [fmin, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def normalize(x, mode="std"):
    """Per-channel demean, then divide by std (or max).

    LEQNet / EQTransformer `_normalize` (LEQNet_utils.py lines 159-174). This is
    what makes STEAD counts and ADXL345 g values comparable: after it, both are
    unit-free. A dead channel (all zeros) is left as zeros.
    """
    x = x - x.mean(axis=0, keepdims=True)
    scale = x.std(axis=0, keepdims=True) if mode == "std" else np.abs(x).max(axis=0, keepdims=True)
    scale[scale == 0] = 1
    return x / scale


# ---------------------------------------------------------------------------
# 3. Cutting windows
# ---------------------------------------------------------------------------

def sliding_windows(x, win, step):
    """All windows of `win` samples, moving `step` samples each time -> (n, win, 3).

    Every project does this for live data, with different sizes:
      E3WS       10 s window, 1 s step     (E3WS_rt.py lines 136-160)
      Kaelynn    60 s window, 10 s step    (fetch_live_data.py lines 48-51)
      TFEQ        2 s window, 1 s step     (data_process_by_crnn.ipynb cell 3)
      Ravishan    2 s window, 0.6 s step   (70% overlap, paper Methods)
    """
    n = (len(x) - win) // step + 1
    if n <= 0:
        return np.empty((0, win, x.shape[1]))
    idx = np.arange(win)[None, :] + step * np.arange(n)[:, None]
    return x[idx]


def windows_ending_after_p(x, p, fs=FS, win_s=10.0, after_p_s=np.arange(0.5, 4.01, 0.5)):
    """Earthquake windows that end 0.5, 1.0, ... 4.0 s after the P arrival.

    The E3WS trick (pb_save_DET_model.py lines 21-22 and 90): each quake gives 8
    training windows, all with P near the right-hand edge. That is exactly what a
    live detector sees in the first seconds of a quake, so training matches use.
    Returns (windows, seconds_after_p).
    """
    win = int(win_s * fs)
    out, kept = [], []
    for t in after_p_s:
        end = int(p + t * fs)
        start = end - win
        if start >= 0 and end <= len(x):
            out.append(x[start:end])
            kept.append(t)
    return np.array(out), np.array(kept)


def phase_segments(x, p, s, fs=FS, win_s=2.0, max_shift_s=0.5, guard_s=2.0, rng=None):
    """Short P, S and noise segments cut around the picks.

    The Ravishan et al. 2026 recipe (paper Methods): 2 s segments around P and S,
    each randomly shifted so the arrival is not always in the same place, plus a
    noise segment taken from the same record at least 2 s away from any arrival.
    Returns dict {'P': ..., 'S': ..., 'noise': ...}; missing ones are None.
    """
    rng = rng or np.random.default_rng()
    win, guard = int(win_s * fs), int(guard_s * fs)

    def around(pick):
        if pick is None or np.isnan(pick):
            return None
        shift = int(rng.uniform(-max_shift_s, max_shift_s) * fs)
        start = int(pick) - win // 2 + shift
        if start < 0 or start + win > len(x):
            return None
        return x[start:start + win]

    picks = [int(v) for v in (p, s) if v is not None and not np.isnan(v)]
    ok = [st for st in range(0, len(x) - win)
          if all(st + win <= pk - guard or st >= pk + guard for pk in picks)]
    noise = x[(st := int(rng.choice(ok))):st + win] if ok else None
    return {"P": around(p), "S": around(s), "noise": noise}


def windows_around_peak(x, fs=FS, duration_s=2, axis=0):
    """2 s windows starting 1 s before the biggest sample, sliding 1 s.

    The TFEQ recipe for their own MEMS recordings (data_process_by_crnn.ipynb
    cell 3): they had no P picks, so they anchored on the peak of the X axis.
    Cheap, but it lands on the strongest shaking (usually S), not on P.
    """
    pk = int(np.argmax(np.abs(x[:, axis])))
    start = max(pk - fs, 0)
    seg = x[start:start + fs * duration_s]
    return sliding_windows(seg - seg.mean(axis=0), win=2 * fs, step=fs)


# ---------------------------------------------------------------------------
# 4. Turning a window into numbers a model can use
# ---------------------------------------------------------------------------

def envelope_300(z, fs=FS):
    """Smooth amplitude envelope of the vertical channel, shrunk to 300 points.

    Kaelynn Rose's LSTM input (model_training_lstm.ipynb cell 12): 1-49.9 Hz
    bandpass, Hilbert envelope, 2 s rolling mean, resample 6000 -> 300. Pass a
    single channel; her version receives all three columns and, as written, fails.
    """
    sos = signal.butter(4, (1, 0.499 * fs), btype="bandpass", fs=fs, output="sos")
    env = np.abs(signal.hilbert(signal.sosfilt(sos, z)))
    smooth = pd.Series(env).rolling(2 * fs, min_periods=1).mean().to_numpy()
    return signal.resample(smooth, 300)


def spectrogram_db(z, fs=FS, nfft=256, overlap=128):
    """Spectrogram of one channel as a numeric array in dB, no image files.

    Kaelynn Rose's CNN input (data_preprocessing.py line 56) uses the same
    NFFT=256 settings but draws a matplotlib PNG, crops the colours to
    -10..25 dB and reloads the picture. Keeping the numbers is faster and lets you
    choose your own scaling for ADXL345 data, whose dB levels are nothing like
    STEAD's counts.
    Returns (freqs, times, S_db) with S_db shaped (n_freqs, n_times).
    """
    f, t, sxx = signal.spectrogram(z, fs=fs, nperseg=nfft, noverlap=overlap)
    return f, t, 10 * np.log10(sxx + 1e-20)


def _moments(weights, axis_vals):
    """Centroid, spread, skewness, kurtosis of a distribution (E3WS style)."""
    total = weights.sum() + 1e-20
    c = (axis_vals * weights).sum() / total
    bw = np.sqrt(((axis_vals - c) ** 2 * weights).sum() / total) + 1e-20
    sk = ((axis_vals - c) ** 3 * weights).sum() / (total * bw ** 3)
    ku = np.sqrt(((axis_vals - c) ** 4 * weights).sum() / (total * bw ** 4))
    return c, bw, np.sign(sk) * np.sqrt(abs(sk)), ku


def _entropy(v, bins):
    p, _ = np.histogram(v, bins=bins)
    p = p[p > 0] / len(v)
    return float(-(p * np.log2(p)).sum())


def mfcc_one_frame(x, fs=FS, n_filters=26, n_coeffs=13, fmin=1.0):
    """13 MFCCs computed over the whole window as a single frame.

    E3WS uses python_speech_features with winlen = the whole window
    (pb_utils_v16.py line 104). This is a small standalone approximation of that
    (Hamming window, mel filterbank, log, DCT), so results will not match theirs
    exactly. Rehman et al. 2026 also build their magnitude features on MFCCs.
    """
    n = len(x)
    spec = np.abs(np.fft.rfft(x * np.hamming(n))) ** 2 / n
    freqs = np.fft.rfftfreq(n, 1 / fs)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = inv(np.linspace(mel(fmin), mel(fs / 2), n_filters + 2))
    energies = np.empty(n_filters)
    for i in range(n_filters):
        lo, mid, hi = edges[i:i + 3]
        up = np.clip((freqs - lo) / (mid - lo), 0, None)
        down = np.clip((hi - freqs) / (hi - mid), 0, None)
        energies[i] = (spec * np.minimum(up, down).clip(0, 1)).sum()
    return dct(np.log(energies + 1e-20), type=2, norm="ortho")[:n_coeffs]


def channel_features(c, fs=FS, prefix=""):
    """35 numbers describing one channel, grouped like E3WS.

    E3WS pb_utils_v16.py lines 75-191: time-domain energy shape, envelope shape,
    zero crossings, Welch power spectrum shape, and MFCCs. Many are ratios or
    shapes, so they depend less on units than raw amplitudes do.
    """
    t = np.arange(len(c)) / fs
    energy = c ** 2
    env = np.abs(signal.hilbert(c))
    env_n = env / (env.max() + 1e-20)
    nper = min(1024, len(c))
    f, psd = signal.welch(c, fs, window="hann", nperseg=nper, noverlap=nper * 3 // 4, detrend=False)

    feats = {}
    tc, tbw, tsk, tku = _moments(energy, t)
    feats.update(energy_max=energy.max(), energy_argmax_s=t[energy.argmax()],
                 energy_centroid_s=tc, energy_spread_s=tbw, energy_skew=tsk,
                 energy_kurt=tku, energy_total=energy.sum())
    feats.update(env_max_over_mean=env.max() / (env.mean() + 1e-20), env_mean=env.mean(),
                 env_std=env.std(), env_frac_above_80pct=(env_n >= 0.8).mean(),
                 env_entropy=_entropy(env, 200))
    feats["zero_cross_per_s"] = ((c[:-1] * c[1:]) < 0).sum() / (len(c) / fs)
    fc, fbw, fsk, fku = _moments(psd, f)
    feats.update(psd_max=psd.max(), psd_peak_hz=f[psd.argmax()], psd_centroid_hz=fc,
                 psd_spread_hz=fbw, psd_skew=fsk, psd_kurt=fku, psd_mean=psd.mean(),
                 psd_std=psd.std(), psd_entropy=_entropy(psd, 50))
    for i, m in enumerate(mfcc_one_frame(c, fs)):
        feats[f"mfcc{i}"] = m
    return {prefix + k: float(v) for k, v in feats.items()}


def polarization_features(x):
    """Shape of the 3-axis motion (E3WS pb_utils_v16.py lines 60-73).

    The covariance of E, N, Z has three eigenvalues. A P wave moves the ground
    mostly along one line, so the biggest eigenvalue dominates; random noise
    spreads energy across all three. The main eigenvector points along the motion.
    This needs all three axes, which is one reason not to throw two away.
    """
    w, v = np.linalg.eigh(np.cov(x.T))
    order = np.argsort(w)
    w, v = w[order], v[:, order]
    main = v[:, -1] * np.sign(v[2, -1] or 1)  # fix sign so Z component is >= 0
    return {"pol_lambda_max": float(w[-1]),
            "pol_linearity": float(w[-1] / (w[0] + w[1] + 1e-20)),
            "pol_vec_E": float(main[0]), "pol_vec_N": float(main[1]), "pol_vec_Z": float(main[2])}


def feature_vector(x, fs=FS, fmin=1.0, fmax=7.0):
    """One XGBoost-ready row for a (n, 3) window: condition, then E3WS-style features."""
    xc = condition(x, fs, fmin, fmax)
    row = polarization_features(xc)
    for i, ch in enumerate("ENZ"):
        row.update(channel_features(xc[:, i], fs, prefix=ch + "_"))
    return row


# ---------------------------------------------------------------------------
# 5. Making more (and harder) training data
# ---------------------------------------------------------------------------

def shift_event(x, p, s, rng):
    """Rotate the trace so the quake starts somewhere else.

    LEQNet `_shift_event` (LEQNet_utils.py lines 281-310), applied to 99% of
    quakes. This fixes the problem Kaelynn Rose reports: STEAD P arrivals
    cluster 5-15 s into the trace, so a model never trained on late arrivals
    misses them. Returns (x, new_p, new_s); a pick that wraps off the end is None.
    """
    k = int(rng.integers(1, len(x)))

    def moved(v):
        if v is None or np.isnan(v) or int(v) + k >= len(x):
            return None
        return int(v) + k

    return np.roll(x, k, axis=0), moved(p), moved(s)


def add_sensor_noise(quake, noise, snr_db, rng=None):
    """Bury a STEAD quake in real noise from your own sensor at a chosen SNR.

    Combines two ideas: LEQNet `_add_noise` (lines 220-231) adds random Gaussian
    noise, and E3WS trains its noise class on the station's own recordings. Here
    the noise is a real ADXL345 window, so the model learns quakes as your sensor
    would see them. Both inputs are normalized first, so units do not matter.
    """
    rng = rng or np.random.default_rng()
    q, nz = normalize(quake), normalize(noise[:len(quake)])
    gain = 10 ** (-snr_db / 20)
    return q + gain * nz


def drop_channels(x, rng, rate=0.5):
    """Zero one or two axes at random (LEQNet `_drop_channel`, lines 186-208).

    Teaches the model to cope with a dead or badly mounted axis.
    """
    if rng.uniform() < rate:
        keep = rng.integers(0, 2, size=3)
        if keep.sum() > 0:
            x = x * keep
    return x


def add_gap(x, rng, rate=0.2):
    """Zero a random stretch (LEQNet `_add_gaps`, lines 210-218).

    Mimics dropped serial data on the logger.
    """
    if rng.uniform() < rate:
        a = int(rng.integers(0, len(x) * 2 // 3))
        b = int(rng.integers(a, len(x) * 11 // 12))
        x = x.copy()
        x[a:b] = 0
    return x


# ---------------------------------------------------------------------------
# 6. Deciding when to raise an alarm
# ---------------------------------------------------------------------------

def persistent_trigger(prob_quake, k=3, threshold=0.8):
    """Alarm only when the mean of the last k window probabilities passes threshold.

    E3WS E3WS_rt.py line 187: with 1 s steps, three windows in a row must agree,
    which removes most one-off spikes (a door slam, a truck) at a cost of about
    2 s of delay. Returns a boolean array, one value per window.
    """
    p = np.asarray(prob_quake, dtype=float)
    rolling = pd.Series(p).rolling(k).mean().to_numpy()
    return np.nan_to_num(rolling) >= threshold


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def synthetic_trace(rng, n=6000, p=1500, s=2300, fs=FS):
    """A fake 60 s, 3-axis record: background noise plus P and S wave packets."""
    t = np.arange(n) / fs
    x = rng.normal(0, 1, (n, 3))
    for onset, amp, freq, axes in ((p, 8, 6.0, (0.3, 0.3, 1.0)), (s, 20, 3.0, (1.0, 0.8, 0.3))):
        tt = np.clip(t - onset / fs, 0, None)
        packet = amp * np.sin(2 * np.pi * freq * tt) * np.exp(-tt / 4) * (t >= onset / fs)
        x += packet[:, None] * np.array(axes)[None, :]
    return x.astype(np.float32)


def demo(x, p, s, label, rng):
    print(f"\n=== {label}: shape {x.shape}, P at {p}, S at {s} ===")
    print("identical channels:", has_identical_channels(x))
    print("live windows (10 s, 1 s step):", sliding_windows(x, 10 * FS, FS).shape)
    if p is not None and not np.isnan(p):
        wins, after = windows_ending_after_p(x, p)
        print("E3WS-style quake windows:", wins.shape, "ending", after.tolist(), "s after P")
        segs = phase_segments(x, p, s, rng=rng)
        print("2 s segments:", {k: None if v is None else v.shape for k, v in segs.items()})
    print("envelope:", envelope_300(x[:, 2]).shape)
    f, t, sdb = spectrogram_db(x[:, 2])
    print("spectrogram (freqs x times):", sdb.shape)
    window = x[-10 * FS:] if p is None or np.isnan(p) else windows_ending_after_p(x, p)[0][-1]
    row = feature_vector(window)
    print(f"feature vector: {len(row)} values, e.g.",
          {k: round(row[k], 3) for k in ("pol_linearity", "Z_psd_peak_hz", "Z_env_max_over_mean")})
    aug, p2, s2 = shift_event(x, p, s, rng)
    print("shifted P/S:", p2, s2)
    noisy = add_sensor_noise(x, synthetic_trace(rng, p=10**9, s=10**9), snr_db=10, rng=rng)
    print("quake + sensor noise:", noisy.shape, "std per axis", noisy.std(axis=0).round(2))
    print("trigger on [.2,.9,.9,.95,.3]:", persistent_trigger([.2, .9, .9, .95, .3]).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stead", nargs=2, metavar=("HDF5", "CSV"), help="STEAD merge.hdf5 and merge.csv")
    ap.add_argument("--logs", help="folder of your logger's CSV files (uses ../prototype/logger/computer/read_logs.py)")
    ap.add_argument("-n", type=int, default=3, help="how many STEAD traces to show")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    if args.stead:
        for name, x, a in read_stead(*args.stead, query="trace_category == 'earthquake_local'", n=args.n):
            demo(x, a.get("p_arrival_sample"), a.get("s_arrival_sample"), name, rng)
    elif args.logs:
        sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "prototype/logger/computer"))
        from read_logs import load, to_windows
        X, starts = to_windows(load(args.logs), seconds=60)
        for i in range(min(args.n, len(X))):
            demo(X[i], None, None, f"logger window {starts.iloc[i]}", rng)
    else:
        demo(synthetic_trace(rng), 1500, 2300, "synthetic quake", rng)


if __name__ == "__main__":
    main()
