"""
Test EQTransformer (Mousavi et al. 2020, MIT licence) on STEAD traces,
then push it toward ADXL345 (MEMS) data quality.

Experiments
  E1  clean STEAD traces as the paper used them (sanity check / reproduction)
  E2  the same quakes as an ADXL345 would record them: converted to
      acceleration, scaled to a peak amplitude in milli-g, sensor noise added,
      quantised to the ADXL345 step. Fed to the model either as acceleration
      (raw MEMS) or integrated back to velocity (what the model was trained on).
  E3  lower sampling rate ("does it work with less cadence?")
  E4  only tau seconds of P-wave in the window ("how much foresight does it
      need?"), i.e. the decision time T_decide of a local warning
  E5  false alarms on noise-only windows: sensor noise, footsteps, door slams,
      a passing truck ("reducing FP"). Original vs conservative model.

Everything a reader needs to trace each number is in this file.
Usage:
  python eqt_mems_test.py --hdf5 100samples.hdf5 --csv 100samples.csv \
        --model EqT_original_model.h5 --model2 EqT_model_conservative.h5 \
        --utils_dir <folder holding EqT_utils.py> --out results
On your full STEAD copy, add --test_list test.npy --n 2000 to use only the
paper's held-out test traces.
"""

import argparse, json, os, sys, time

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # EqT was written for Keras 2
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd, h5py
from scipy import signal

FS = 100  # STEAD and EqT: 100 samples per second
NWIN = 6000  # EqT input: 60 s x 3 channels (E, N, Z)
G_MG = 1000.0  # 1 g = 1000 milli-g


# ---------------------------------------------------------------- model ----
def load_eqt(path, utils_dir):
    sys.path.insert(0, utils_dir)
    from EqT_utils import f1, SeqSelfAttention, FeedForward, LayerNormalization
    from tensorflow.keras.models import load_model

    return load_model(
        path,
        compile=False,
        custom_objects={
            "SeqSelfAttention": SeqSelfAttention,
            "FeedForward": FeedForward,
            "LayerNormalization": LayerNormalization,
            "f1": f1,
        },
    )


BANDPASS = True  # set by --no_bandpass; EqT was trained on 1-45 Hz band-passed STEAD windows


def prefilter(x):
    """Band-pass 1-45 Hz, the band EqT was trained on. Sensor noise is white up to 50 Hz,
    which the model never saw in training, so MEMS data must be filtered the same way."""
    if not BANDPASS:
        return x
    sos = signal.butter(4, [1, 45], "bandpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def normalize(x):
    """EqT tester default ('std'): remove the mean, divide each channel by its std."""
    x = prefilter(x)
    x = x - x.mean(axis=0, keepdims=True)
    s = x.std(axis=0, keepdims=True)
    s[s == 0] = 1
    return x / s


def run(model, windows, batch=64):
    """windows: (n, 6000, 3). Returns detection, P and S probability, each (n, 6000)."""
    X = np.stack([normalize(w.astype(np.float64)) for w in windows]).astype(np.float32)
    d, p, s = model.predict(X, batch_size=batch, verbose=0)
    return d[..., 0], p[..., 0], s[..., 0]


def score(det, pp, sp, p_true, s_true, det_thr=0.5, pick_thr=0.1):
    """Per window: detected?, P pick error (s), S pick error (s)."""
    out = []
    for i in range(len(det)):
        # A detection only counts if the detection curve is high at the true P arrival
        # (within 1 s after it). Without a P time (noise windows) any sample counts.
        if p_true is None:
            detected = det[i].max() >= det_thr
        else:
            detected = det[i][p_true[i] : p_true[i] + FS].max() >= det_thr
        p_err = (
            (np.argmax(pp[i]) - p_true[i]) / FS
            if (p_true is not None and pp[i].max() >= pick_thr)
            else np.nan
        )
        s_err = (
            (np.argmax(sp[i]) - s_true[i]) / FS
            if (s_true is not None and sp[i].max() >= pick_thr)
            else np.nan
        )
        out.append((detected, p_err, s_err, det[i].max()))
    return pd.DataFrame(out, columns=["detected", "p_err_s", "s_err_s", "det_max"])


def summarise(df):
    pe, se = df.p_err_s.abs(), df.s_err_s.abs()
    return {
        "n": len(df),
        "detected": round(df.detected.mean(), 3),
        "P within 0.5 s": round((pe <= 0.5).mean(), 3),
        "P median abs err s": round(pe.median(), 3) if pe.notna().any() else None,
        "S within 0.5 s": round((se <= 0.5).mean(), 3),
        "S median abs err s": round(se.median(), 3) if se.notna().any() else None,
    }


# ------------------------------------------------------- MEMS simulation ----
def to_accel(v):
    """STEAD BH traces are velocity (counts). Differentiate to get the shape of acceleration."""
    return np.gradient(v, 1.0 / FS, axis=0)


def to_velocity(a):
    """Integrate acceleration back to velocity, high-passing at 0.5 Hz to stop drift."""
    b, aa = signal.butter(2, 0.5, "highpass", fs=FS)
    v = np.cumsum(a, axis=0) / FS
    return signal.filtfilt(b, aa, v, axis=0)


def mems(trace_v, peak_mg, noise_mg, lsb_mg, rng):
    """Record a STEAD quake as an ADXL345 would.
    peak_mg  peak |acceleration| of the quake on any channel, in milli-g
    noise_mg sensor noise (rms, white) per channel
    lsb_mg   quantisation step: 3.9 mg plain full-res, ~0.24 mg for the 1600->100 Hz summing logger
    """
    a = to_accel(trace_v - trace_v.mean(axis=0))
    a = a / np.abs(a).max() * peak_mg
    a = a + rng.normal(0, noise_mg, a.shape)
    return np.round(a / lsb_mg) * lsb_mg


def noise_window(kind, noise_mg, lsb_mg, rng):
    """60 s of noise only, in milli-g. Disturbance shapes are simple stand-ins;
    replace them with your own logged footsteps/doors/traffic once you have them."""
    n = rng.normal(0, noise_mg, (NWIN, 3))
    t = np.arange(NWIN) / FS

    def burst(t0, f, dur, amp, axes=(0, 1, 2)):
        env = np.exp(-np.clip(t - t0, 0, None) / dur) * (t >= t0)
        for ax in axes:
            n[:, ax] += (
                amp
                * rng.uniform(0.5, 1.0)
                * env
                * np.sin(2 * np.pi * f * (t - t0) + rng.uniform(0, 6.3))
            )

    if (
        kind == "footsteps"
    ):  # a walk past: 1 step every ~0.55 s for ~8 s, 15-25 Hz, decays in 0.05 s
        t0 = rng.uniform(5, 45)
        for k in range(15):
            burst(
                t0 + 0.55 * k + rng.normal(0, 0.03), rng.uniform(15, 25), 0.05, rng.uniform(10, 40)
            )
    elif kind == "door":  # one or two slams, broadband-ish 8-20 Hz, decay 0.15 s, strong
        for _ in range(rng.integers(1, 3)):
            burst(rng.uniform(5, 50), rng.uniform(8, 20), 0.15, rng.uniform(30, 120))
    elif kind == "truck":  # 10-20 s of 4-12 Hz rumble that swells and fades
        t0, dur, f = rng.uniform(5, 30), rng.uniform(10, 20), rng.uniform(4, 12)
        env = np.exp(-0.5 * ((t - t0 - dur / 2) / (dur / 4)) ** 2)
        for ax in range(3):
            n[:, ax] += (
                rng.uniform(5, 25)
                * env
                * np.sin(2 * np.pi * (f + 0.3 * ax) * t + rng.uniform(0, 6.3))
            )
    return np.round(n / lsb_mg) * lsb_mg


def decimate_back(x, fs_new):
    """Simulate a logger that only samples at fs_new, then resample to 100 Hz for the model."""
    q = FS // fs_new
    lo = signal.decimate(x, q, axis=0, zero_phase=True)
    return signal.resample(lo, NWIN, axis=0)


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model2")
    ap.add_argument("--utils_dir", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--test_list")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n_noise", type=int, default=100)
    ap.add_argument("--no_bandpass", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global BANDPASS
    BANDPASS = not a.no_bandpass
    rng = np.random.default_rng(a.seed)

    meta = pd.read_csv(a.csv, low_memory=False)
    meta = meta[meta.trace_category == "earthquake_local"]
    if a.test_list:
        meta = meta[meta.trace_name.isin(set(np.load(a.test_list, allow_pickle=True)))]
    meta = meta.head(a.n).reset_index(drop=True)
    with h5py.File(a.hdf5, "r") as f:
        g = f["data"] if "data" in f else f
        V = np.stack([np.array(g[k], dtype=np.float64) for k in meta.trace_name])
    P = meta.p_arrival_sample.astype(int).values
    S = meta.s_arrival_sample.astype(int).values
    print(f"{len(V)} earthquake traces loaded", flush=True)

    models = {"original": load_eqt(a.model, a.utils_dir)}
    if a.model2:
        models["conservative"] = load_eqt(a.model2, a.utils_dir)
    rows, t_start = [], time.time()

    def add(exp, setting, model_name, df):
        r = {"experiment": exp, "setting": setting, "model": model_name, **summarise(df)}
        rows.append(r)
        print(r, flush=True)

    for mn, m in models.items():
        # E1 clean
        d, p, s = run(m, V)
        add("E1 clean STEAD", "as published", mn, score(d, p, s, P, S))

        # E2 MEMS amplitude x noise x input form
        for noise_mg, lsb_mg, logger in [
            (4.0, 3.9, "plain ADXL345 (4 mg noise, 3.9 mg step)"),
            (1.0, 0.244, "summing logger (1 mg noise, 0.24 mg step)"),
        ]:
            for peak in [2, 5, 10, 20, 50, 100]:
                A = np.stack([mems(v, peak, noise_mg, lsb_mg, rng) for v in V])
                d, p, s = run(m, A)
                add(
                    "E2 MEMS, fed as acceleration",
                    f"{logger}; peak {peak} mg",
                    mn,
                    score(d, p, s, P, S),
                )
                Vv = np.stack([to_velocity(x) for x in A])
                d, p, s = run(m, Vv)
                add(
                    "E2 MEMS, integrated to velocity",
                    f"{logger}; peak {peak} mg",
                    mn,
                    score(d, p, s, P, S),
                )

        # E3 cadence (clean traces)
        for fs_new in [50, 25, 20, 10]:
            d, p, s = run(m, np.stack([decimate_back(v, fs_new) for v in V]))
            add("E3 lower sampling rate", f"{fs_new} Hz", mn, score(d, p, s, P, S))

        # E4 foresight: window ends tau s after P; everything before the quake is sensor noise
        for tau in [0.5, 1, 2, 3, 5, 10]:
            W, Pn = [], []
            for v, p0 in zip(V, P):
                A = mems(v, 50, 1.0, 0.244, rng)  # a strong local quake on the summing logger
                end = int(tau * FS)
                w = rng.normal(0, 1.0, (NWIN, 3))
                seg = A[max(0, p0 - (NWIN - end)) : p0 + end]
                w[NWIN - len(seg) :] = seg
                W.append(to_velocity(np.round(w / 0.244) * 0.244))
                Pn.append(NWIN - end)
            d, p, s = run(m, np.stack(W))
            add(
                "E4 seconds of P-wave available",
                f"{tau} s after P (peak 50 mg, summing logger)",
                mn,
                score(d, p, s, np.array(Pn), None),
            )
            # Control: the same windows with no quake in them. If these also "detect" in the
            # same spot, the E4 detection is an artefact of the window edge, not the P-wave.
            C = [
                to_velocity(np.round(rng.normal(0, 1.0, (NWIN, 3)) / 0.244) * 0.244)
                for _ in range(len(V))
            ]
            d, p, s = run(m, np.stack(C))
            add(
                "E4 control (no quake)",
                f"window edge at {tau} s, noise only",
                mn,
                score(d, p, s, np.array(Pn), None),
            )

        # E5 false alarms on noise only
        for kind in ["sensor noise only", "footsteps", "door", "truck"]:
            for form in ["acceleration", "velocity"]:
                N = [
                    noise_window(
                        kind.split()[0] if kind != "sensor noise only" else "quiet", 1.0, 0.244, rng
                    )
                    for _ in range(a.n_noise)
                ]
                if form == "velocity":
                    N = [to_velocity(x) for x in N]
                d, p, s = run(m, np.stack(N))
                df = score(d, p, s, None, None)
                r = {
                    "experiment": "E5 false alarms (noise only)",
                    "setting": f"{kind}, fed as {form}",
                    "model": mn,
                    "n": len(df),
                    "false alarm share @0.5": round(df.detected.mean(), 3),
                    "false alarm share @0.2": round((df.det_max >= 0.2).mean(), 3),
                    "median det prob": round(df.det_max.median(), 3),
                }
                rows.append(r)
                print(r, flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "eqt_results.csv"), index=False)
    json.dump(
        {
            "n_quakes": len(V),
            "seed": a.seed,
            "runtime_s": round(time.time() - t_start, 1),
            "magnitudes": [float(meta.source_magnitude.min()), float(meta.source_magnitude.max())],
            "distance_km": [
                float(meta.source_distance_km.min()),
                float(meta.source_distance_km.max()),
            ],
        },
        open(os.path.join(a.out, "run_info.json"), "w"),
        indent=1,
    )
    print("done in", round(time.time() - t_start), "s")


if __name__ == "__main__":
    main()
