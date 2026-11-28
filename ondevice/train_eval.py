#!/usr/bin/env python3
"""train_eval.py - train and test the two-stage on-node detector.

What it does, matching the plan in the project doc:
  * trains on your own sensor's noise (or synthetic stand-in noise) as the "no quake" class
  * buries STEAD quakes in that noise at -5 to 20 dB SNR, so the model learns to find
    P-waves through MEMS noise
  * band-passes 1-7 Hz and uses 15 P-wave features that an ESP32 can compute
  * two modes: "trigger" (an STA/LTA trigger, then a small XGBoost model confirms or rejects it)
    and "scan" (the model checks a window every 0.5 s, no trigger)
  * tries several decision windows (default 0.5, 1, 2 and 3 s after the trigger)
  * scores each setting three ways: share of quakes detected, false alarms per hour,
    and delay after the P-wave, for one sensor and for 2-of-3 sensor voting
  * picks the alarm threshold from a false-alarm target (default 1 per day)

Run:
  python ondevice/train_eval.py --quick                      # synthetic data, a first look
  python ondevice/train_eval.py                              # synthetic data, full size
  python ondevice/train_eval.py --stead merge.hdf5 merge.csv --logs path/to/quake_data
  python ondevice/train_eval.py --windows 1,2 --fa-per-day 0.5

Outputs (in --out, default results_ondevice/):
  summary.md            the tables
  results.csv           every number in the tables
  model_<mode>_W<w>.json   the trained XGBoost model for that mode and window
  config_<mode>_W<w>.json  its threshold and settings, for export_esp32.py

Splits are by earthquake and by noise recording, never by window, and the test set is
the same for every window length. Results on synthetic data only show that the code
runs end to end; they say nothing about real quakes or your sensor.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "stead"))
sys.path.insert(0, os.path.join(ROOT, "hardware", "logger", "computer"))

import node_dsp as D  # noqa: E402
import stead_experiments as SE  # noqa: E402  (data loaders and synthetic stand-ins)

FS = D.FS
LSB_G = SE.LSB_G
LEAD_S, TAIL_S = 25.0, 20.0     # quake streams: seconds of noise before P, seconds kept after P
LABEL_BEFORE_S, LABEL_AFTER_S = 0.5, 3.0   # a trigger this close to P counts as the quake
SNR_RANGE = (-5.0, 20.0)        # dB, quake energy in the 3 s after P over the sensor noise
VOTE_S = 1.0                    # 2-of-3 voting: decisions must fall within this many seconds
VOTE_DEAD_S = 30.0              # one voted false alarm per 30 s at most


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(args, rng):
    if args.stead:
        recs = SE.load_stead(args.stead[0], args.stead[1], args.n_quake, 0,
                             query=args.stead_query, seed=args.seed)
        quakes = [r for r in recs if r.family == "quake"]
    else:
        n_ev = 120 if args.quick else 400
        quakes = SE.synthetic_quakes(rng, n_ev, stations=1)
    if args.logs:
        noise = SE.load_logs(args.logs, chunk_min=10, labels_csv=args.log_labels,
                             max_hours=args.max_log_hours)
    else:
        streams, minutes = (12, 15) if args.quick else (30, 20)
        noise = SE.synthetic_own_noise(rng, streams, minutes)
    return quakes, noise


def split_groups(recs, rng, frac=(0.6, 0.2, 0.2)):
    groups = sorted({r.group for r in recs})
    rng.shuffle(groups)
    a = int(round(frac[0] * len(groups)))
    b = a + int(round(frac[1] * len(groups)))
    part = {g: (0 if i < a else 1 if i < b else 2) for i, g in enumerate(groups)}
    out = ([], [], [])
    for r in recs:
        out[part[r.group]].append(r)
    return out


def quake_segment(rec):
    """The quake from P to TAIL_S after P, with the pre-P mean removed.

    Only the part from P on is added to your noise. Adding the seismometer's own pre-P
    noise as well would give the model an easy clue (STEAD background appearing a few
    seconds before P) that a real ADXL345 never shows.
    """
    base = rec.x[: max(rec.p, 1)].astype(np.float64).mean(axis=0)
    q = rec.x[rec.p:rec.p + int(TAIL_S * FS)].astype(np.float64) - base
    need = int(TAIL_S * FS)
    if len(q) < need:
        q = np.vstack([q, np.zeros((need - len(q), 3))])
    q[:5] *= np.linspace(0.2, 1.0, 5)[:, None]  # soften the first 0.05 s so the onset is not a step
    return q


def noise_piece(noise_recs, n, rng):
    """A random stretch of n samples from one noise recording (long enough ones only)."""
    long_enough = [r for r in noise_recs if len(r.x) >= n]
    r = long_enough[int(rng.integers(len(long_enough)))]
    s = int(rng.integers(0, len(r.x) - n + 1))
    return r.x[s:s + n].astype(np.float64)


def quake_stream(qrec, noise_recs, rng, snr_db, gain=1.0):
    """A quake buried in own-sensor noise, with LEAD_S of noise before P. Returns x and P sample.

    SNR is the quake's first 3 s after P over the whole noise stretch (all 3 axes), as in
    stead_experiments.bury_in_sensor_noise.
    """
    q = quake_segment(qrec)
    p = int(LEAD_S * FS)
    n = p + len(q)
    nz = noise_piece(noise_recs, n, rng)
    noise_std = (nz - nz.mean(axis=0)).std()
    scale = gain * noise_std * 10 ** (snr_db / 20) / (q[:3 * FS].std() + 1e-30)
    x = nz.copy()
    x[p:] += scale * q
    return np.round(x / LSB_G) * LSB_G, p


# ---------------------------------------------------------------------------
# Building training rows and scoring
# ---------------------------------------------------------------------------

def label_window(t0, p, window_n):
    """1: starts 0.5 s before to 3 s after P. 0: ends before P. -1: anything else (left out)."""
    d = (t0 - p) / FS
    if -LABEL_BEFORE_S <= d <= LABEL_AFTER_S:
        return 1
    return 0 if t0 + window_n <= p else -1


def is_hit(t0, p, window_n):
    """A window that sees the P-wave and starts no later than 3 s after it."""
    return t0 + window_n > p and (t0 - p) / FS <= LABEL_AFTER_S


def rows_from_quakes(quakes, noise, rng, window_s, mode, copies, snr_range=SNR_RANGE):
    X, y = [], []
    wn = int(round(window_s * FS))
    for q in quakes:
        for _ in range(copies):
            snr = rng.uniform(*snr_range)
            x, p = quake_stream(q, noise, rng, snr)
            for d in D.detect(x, window_s, mode=mode):
                lab = label_window(d["t0"], p, wn)
                if lab >= 0:
                    X.append(d["features"])
                    y.append(lab)
    return X, y


def rows_from_noise(noise, window_s, mode):
    X = []
    for r in noise:
        X.extend(d["features"] for d in D.detect(r.x, window_s, mode=mode))
    return X


def train_model(X, y, seed, trees):
    from xgboost import XGBClassifier

    y = np.asarray(y)
    pos, neg = max(int(y.sum()), 1), max(int(len(y) - y.sum()), 1)
    m = XGBClassifier(n_estimators=trees, max_depth=3, learning_rate=0.1, subsample=0.8,
                      colsample_bytree=0.8, min_child_weight=1.0, scale_pos_weight=neg / pos,
                      eval_metric="logloss", n_jobs=4, random_state=seed)
    m.fit(np.asarray(X), y)
    return m


def pick_threshold(dets_per_rec, hours, fa_per_day, floor):
    """Lowest threshold that keeps validation false alarms within the target."""
    allowed = int(np.floor(fa_per_day / 24.0 * hours))
    for thr in np.round(np.arange(floor, 1.0, 0.005), 3):
        if sum(len(D.alarms(d, thr)) for d in dets_per_rec) <= allowed:
            return float(thr)
    return 0.999


def first_detection(dets, p, window_n, thr):
    """Decision sample of the first window that sees the quake and passes thr, or None."""
    for d in dets:
        if is_hit(d["t0"], p, window_n) and (thr is None or d["score"] >= thr):
            return d["decide"]
    return None


def voted_alarm_times(times_per_sensor):
    """Times (samples) at which at least 2 sensors confirmed within VOTE_S of each other."""
    ev = sorted((t, i) for i, ts in enumerate(times_per_sensor) for t in ts)
    alarms, last = [], -np.inf
    for k, (t, i) in enumerate(ev):
        if t - last < VOTE_DEAD_S * FS:
            continue
        if any(j != i and t - tj <= VOTE_S * FS for tj, j in ev[:k]):
            alarms.append(t)
            last = t
    return alarms


def evaluate(model, thr, quakes, noise, rng, window_s, mode, snrs):
    """Test-set numbers for one setting: one sensor, STA/LTA alone, and 2-of-3 voting."""
    out = dict(mode=mode, window_s=window_s, threshold=thr)
    wn = int(round(window_s * FS))
    noise_hours = sum(len(r.x) for r in noise) / FS / 3600

    # one sensor, and stage 1 on its own
    det, det_sl, delays, snr_hit = [], [], [], []
    for q, snr in zip(quakes, snrs):
        x, p = quake_stream(q, noise, rng, snr)
        dets = D.detect(x, window_s, model, mode)
        t = first_detection(dets, p, wn, thr)
        det.append(t is not None)
        snr_hit.append((snr, t is not None))
        det_sl.append(first_detection(dets, p, wn, None) is not None)
        if t is not None:
            delays.append((t - p) / FS)
    fa, fa_sl = 0, 0
    for r in noise:
        dets = D.detect(r.x, window_s, model, mode)
        fa_sl += len(dets)
        fa += len(D.alarms(dets, thr))
    trig = mode == "trigger"
    out.update(detected=np.mean(det), fa_per_h=fa / noise_hours,
               delay_median_s=np.median(delays) if delays else np.nan,
               delay_p90_s=np.percentile(delays, 90) if delays else np.nan,
               stalta_detected=np.mean(det_sl) if trig else np.nan,
               stalta_fa_per_h=fa_sl / noise_hours if trig else np.nan,
               noise_hours=noise_hours, n_quakes=len(quakes))
    sh = pd.DataFrame(snr_hit, columns=["snr", "hit"])
    for lo, hi in ((-99, 0), (0, 5), (5, 10), (10, 99)):
        sel = sh[(sh.snr >= lo) & (sh.snr < hi)]
        out[f"detected_snr_{lo}_{hi}"] = sel.hit.mean() if len(sel) else np.nan

    # 2-of-3 voting: the same quake on 3 sensors, each with its own noise
    vdet, vdelays = [], []
    for q, snr in zip(quakes, snrs):
        times = []
        for _ in range(3):
            x, p = quake_stream(q, noise, rng, snr, gain=rng.uniform(0.9, 1.1))
            t = first_detection(D.detect(x, window_s, model, mode), p, wn, thr)
            if t is not None:
                times.append(t)
        times.sort()
        ok = len(times) >= 2 and times[1] - times[0] <= VOTE_S * FS
        vdet.append(ok)
        if ok:
            vdelays.append((times[1] - p) / FS)
    # noise: three different recordings played side by side
    vfa, vhours = 0, 0.0
    order = list(range(len(noise)))
    for k in range(0, len(order) - 2, 3):
        trio = [noise[order[k + j]] for j in range(3)]
        n = min(len(r.x) for r in trio)
        times = [D.alarms(D.detect(r.x[:n], window_s, model, mode), thr) for r in trio]
        vfa += len(voted_alarm_times(times))
        vhours += n / FS / 3600
    out.update(vote_detected=np.mean(vdet), vote_fa_per_h=vfa / vhours if vhours else np.nan,
               vote_delay_median_s=np.median(vdelays) if vdelays else np.nan)
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def fmt(v, f="{:.2f}"):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)


def write_report(res, path, header):
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(path, "results.csv"), index=False)
    L = ["# On-node detector results", "", header, "",
         "Modes: **trigger** = STA/LTA starts a window and the model confirms it (two-stage); "
         "**scan** = the model checks a window every 0.5 s with no trigger.", "",
         "Detected = share of test quakes where a window that sees the P-wave, starting no later than "
         "3 s after it, passes the threshold. Delay = seconds from the P-wave reaching the sensor to "
         "the decision. False alarms are counted on test noise recordings only, at most one per 5 s.", "",
         "## One sensor", "",
         "| mode | window s | threshold | detected | false alarms/h | false alarms/day | delay median s | delay p90 s |",
         "|---|---|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['mode']} | {r['window_s']:g} | {r['threshold']:.3f} | {fmt(r['detected'])} | "
                 f"{fmt(r['fa_per_h'])} | {fmt(r['fa_per_h'] * 24, '{:.1f}')} | {fmt(r['delay_median_s'])} | "
                 f"{fmt(r['delay_p90_s'])} |")
    L += ["", "## Detected by SNR (one sensor)", "",
          "| mode | window s | SNR < 0 dB | 0-5 dB | 5-10 dB | >= 10 dB |", "|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['mode']} | {r['window_s']:g} | {fmt(r['detected_snr_-99_0'])} | {fmt(r['detected_snr_0_5'])} | "
                 f"{fmt(r['detected_snr_5_10'])} | {fmt(r['detected_snr_10_99'])} |")
    L += ["", "## Stage 1 alone (STA/LTA, no model) vs both stages, trigger mode", "",
          "| window s | STA/LTA detected | STA/LTA false alarms/h | with model detected | with model false alarms/h |",
          "|---|---|---|---|---|"]
    for r in res:
        if r["mode"] == "trigger":
            L.append(f"| {r['window_s']:g} | {fmt(r['stalta_detected'])} | {fmt(r['stalta_fa_per_h'])} | "
                     f"{fmt(r['detected'])} | {fmt(r['fa_per_h'])} |")
    L += ["", "## 2-of-3 sensor voting", "",
          "Each test quake is played on 3 sensors with different noise. Noise-only false alarms use 3 "
          "different noise recordings side by side, so a disturbance never reaches more than one sensor. "
          "In a real building a truck or a slammed door can shake all 3, so measure this on real "
          "recordings from all 3 sensors before trusting it.", "",
          "| mode | window s | detected | false alarms/h | delay median s |", "|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['mode']} | {r['window_s']:g} | {fmt(r['vote_detected'])} | {fmt(r['vote_fa_per_h'])} | "
                 f"{fmt(r['vote_delay_median_s'])} |")
    with open(os.path.join(path, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stead", nargs=2, metavar=("HDF5", "CSV"), help="real STEAD files (default: synthetic quakes)")
    ap.add_argument("--stead-query", default="source_distance_km < 100",
                    help="pandas filter on STEAD quakes (default: within 100 km, the on-site case)")
    ap.add_argument("--n-quake", type=int, default=2000)
    ap.add_argument("--logs", help="logger data folder with your own ADXL345 noise (default: synthetic)")
    ap.add_argument("--log-labels", help="CSV start_utc,end_utc,kind marking footsteps, doors, ...")
    ap.add_argument("--max-log-hours", type=float, default=None)
    ap.add_argument("--windows", default="0.5,1,2,3", help="decision windows to test, seconds")
    ap.add_argument("--modes", default="trigger,scan", help="trigger (STA/LTA + model), scan (model every 0.5 s)")
    ap.add_argument("--fa-per-day", type=float, default=1.0, help="false-alarm target for the threshold")
    ap.add_argument("--min-threshold", type=float, default=0.5)
    ap.add_argument("--trees", type=int, default=150, help="XGBoost trees (small, so it fits on the ESP32)")
    ap.add_argument("--copies", type=int, default=2, help="noisy copies of each training quake")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="small synthetic data")
    ap.add_argument("--out", default="results_ondevice")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    quakes, noise = load_data(args, rng)
    q_tr, q_va, q_te = split_groups(quakes, rng)
    n_tr, n_va, n_te = split_groups(noise, rng)
    test_snrs = rng.uniform(*SNR_RANGE, len(q_te))
    src = ("STEAD" if args.stead else "synthetic") + " quakes, " + ("logger" if args.logs else "synthetic") + " noise"
    hours = [sum(len(r.x) for r in part) / FS / 3600 for part in (n_tr, n_va, n_te)]
    header = (f"Data: {src}. Quakes train/val/test {len(q_tr)}/{len(q_va)}/{len(q_te)}; noise hours "
              f"{hours[0]:.1f}/{hours[1]:.1f}/{hours[2]:.1f}. Threshold target {args.fa_per_day:g} false "
              f"alarms per day on validation noise (floor {args.min_threshold:g}). Seed {args.seed}.")
    if not args.stead or not args.logs:
        header += "\n\n> Synthetic stand-in data. These numbers only show the code works end to end."
    print(header)

    res = []
    for mode in args.modes.split(","):
        for w in [float(v) for v in args.windows.split(",")]:
            t = time.time()
            r_seed = np.random.default_rng(args.seed + 1)
            Xq, yq = rows_from_quakes(q_tr, n_tr, r_seed, w, mode, args.copies)
            Xn = rows_from_noise(n_tr, w, mode)
            X, y = Xq + Xn, yq + [0] * len(Xn)
            model = train_model(X, y, args.seed, args.trees)
            val = [D.detect(r.x, w, model, mode) for r in n_va]
            thr = pick_threshold(val, hours[1], args.fa_per_day, args.min_threshold)
            out = evaluate(model, thr, q_te, n_te, np.random.default_rng(args.seed + 2), w, mode, test_snrs)
            out.update(train_rows=len(y), train_pos=int(np.sum(y)))
            res.append(out)
            tag = f"{mode}_W{w:g}"
            model.save_model(os.path.join(args.out, f"model_{tag}.json"))
            with open(os.path.join(args.out, f"config_{tag}.json"), "w") as f:
                json.dump(dict(mode=mode, window_s=w, threshold=thr, features=D.FEATURES, fs=FS, band=D.BAND,
                               sta_s=D.STA_S, lta_s=D.LTA_S, trig_on=D.TRIG_ON, trig_off=D.TRIG_OFF,
                               step_s=D.STEP_S, holdoff_s=D.HOLDOFF_S, warmup_s=D.WARMUP_S, leak=D.LEAK,
                               data=src, seed=args.seed), f, indent=1)
            print(f"{mode}, window {w:g} s: detected {out['detected']:.2f}, {out['fa_per_h']:.2f} false "
                  f"alarms/h, delay {out['delay_median_s']:.2f} s ({time.time() - t:.0f} s)")
    write_report(res, args.out, header)


if __name__ == "__main__":
    main()
