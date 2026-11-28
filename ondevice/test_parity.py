#!/usr/bin/env python3
"""test_parity.py - check that the ESP32 C code gives the same results as the Python code.

It trains a small model on synthetic data, exports it with export_esp32.py, compiles
firmware/host_test/run_node.c with gcc, runs both versions on the same recordings,
and compares the windows, the 15 features, the scores and the alarms, in both modes.

Run:  python ondevice/test_parity.py      (needs gcc)
"""

import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import export_esp32 as E  # noqa: E402
import node_dsp as D  # noqa: E402
import train_eval as T  # noqa: E402

FW = os.path.join(ROOT, "firmware")


def run_c(tmp, x):
    exe = os.path.join(tmp, "run_node")
    data = "\n".join(f"{float(a)!r},{float(b)!r},{float(c)!r}" for a, b, c in x) + "\n"
    out = subprocess.run([exe], input=data, capture_output=True, text=True, check=True).stdout
    rows = [list(map(float, ln.split(","))) for ln in out.strip().splitlines()]
    return np.array(rows) if rows else np.zeros((0, 4 + D.N_FEATURES))


def check(mode, window_s, seed=0):
    rng = np.random.default_rng(seed)
    quakes = T.SE.synthetic_quakes(rng, 40, stations=1)
    noise = T.SE.synthetic_own_noise(rng, 6, 10)
    Xq, yq = T.rows_from_quakes(quakes[:30], noise[:4], rng, window_s, mode, copies=1)
    Xn = T.rows_from_noise(noise[:4], window_s, mode)
    model = T.train_model(Xq + Xn, yq + [0] * len(Xn), seed, 60)
    thr = 0.5
    with tempfile.TemporaryDirectory() as tmp:
        mpath, cpath = os.path.join(tmp, "m.json"), os.path.join(tmp, "c.json")
        model.save_model(mpath)
        import json
        with open(cpath, "w") as f:
            json.dump(dict(mode=mode, window_s=window_s, threshold=thr), f)
        E.export(mpath, cpath, tmp)
        shutil.copy(os.path.join(FW, "esp32_detector", "node_dsp.h"), tmp)
        subprocess.run(["gcc", "-O2", "-std=c99", "-Wall", "-I", tmp,
                        os.path.join(FW, "host_test", "run_node.c"), "-lm", "-o", os.path.join(tmp, "run_node")],
                       check=True)
        worst = dict(windows=0, mismatched_windows=0, feature=0.0, score=0.0, alarms_differ=0)
        recs = [T.quake_stream(q, noise[4:], rng, rng.uniform(-5, 20))[0] for q in quakes[30:]]
        recs += [r.x for r in noise[4:]]
        for x in recs:
            py = D.detect(x, window_s, model, mode)
            c = run_c(tmp, x)
            worst["windows"] += len(py)
            if len(py) != len(c) or any(int(c[k, 0]) != d["t0"] for k, d in enumerate(py)):
                worst["mismatched_windows"] += 1
                continue
            if not py:
                continue
            fp = np.array([d["features"] for d in py])
            sp = np.array([d["score"] for d in py])
            worst["feature"] = max(worst["feature"], float(np.max(np.abs(fp - c[:, 4:]) / (1 + np.abs(fp)))))
            worst["score"] = max(worst["score"], float(np.max(np.abs(sp - c[:, 2]))))
            a_py = set(D.alarms(py, thr))
            a_c = {int(c[k, 1]) for k in range(len(c)) if c[k, 3] == 1}
            worst["alarms_differ"] += a_py != a_c
    ok = (worst["mismatched_windows"] == 0 and worst["feature"] < 1e-9 and worst["score"] < 1e-5
          and worst["alarms_differ"] == 0)
    print(f"{mode:7s} window {window_s:g} s: {worst['windows']} windows, "
          f"{worst['mismatched_windows']} recordings with different windows, "
          f"max feature diff {worst['feature']:.1e}, max score diff {worst['score']:.1e}, "
          f"{worst['alarms_differ']} recordings with different alarms -> {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    if not shutil.which("gcc"):
        raise SystemExit("gcc not found")
    results = [check(m, w) for m in ("trigger", "scan") for w in (0.5, 1.0, 2.0)]
    sys.exit(0 if all(results) else 1)
