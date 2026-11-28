"""calibrate.py - put a quakelog recording on a Julian-Date time scale (t = 0 at the start)
and measure what each logged activity does to the sensor.

Use it in Colab (see calibration_colab.ipynb) next to read_logs.py:

    from read_logs import load
    import calibrate as cal

    df  = load("quake_data")                         # sensor samples (read_logs.py)
    ev  = cal.load_activity("activity_2026....csv")  # what you were doing (activity_log.py)
    jd0 = cal.set_t0(df, ev)                         # t = 0 at the first sample; adds t_s columns
    cal.add_motion(df)                               # removes gravity, adds hx_g.. and amag_mg
    cal.plot_overview(df, ev, jd0)                   # whole run, events drawn on top
    table = cal.event_table(df, ev)                  # one row per event: how big, how detectable
    cal.plot_events(df, ev)                          # zoom on each event
    cal.plot_impacts(table)                          # which activities stand out most

Times: everything is UTC. jd = t_unix / 86400 + 2440587.5, and t_s = (jd - jd0) * 86400
seconds since t = 0. A float64 Julian Date resolves about 40 microseconds, far finer than the
10 ms between samples, so no precision is lost.

Needs: numpy, pandas, scipy, matplotlib (all preinstalled in Colab).
"""

import numpy as np
import pandas as pd
from scipy import signal

UNIX_EPOCH_JD = 2440587.5
RATE_HZ = 100

# Axis colours: first three slots of a colour-blind-checked palette (blue, orange, aqua).
AXIS_COLOR = {"x": "#2a78d6", "y": "#eb6834", "z": "#1baf7a"}
INK, MUTED, SHADE = "#0b0b0b", "#52514e", "#d9d8d3"

QUIET_WORDS = ("quiet", "baseline")


# ---------------------------------------------------------------- activity log

def load_activity(paths):
    """Read one or more activity_log.py CSVs into a table of events.

    Returns one row per event with columns:
      label, kind ('span' = something that lasted, 'mark' = an instant),
      t_start_unix, t_end_unix (equal for marks), jd_start, jd_end, quiet (True for quiet/baseline spans)
    A start with no matching end is closed at the next 'info' line (end of the log).
    """
    if isinstance(paths, str):
        paths = [paths]
    rows = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    rows = rows.drop_duplicates()  # the same log uploaded twice
    rows = rows.sort_values("t_unix", kind="stable").reset_index(drop=True)

    events, open_spans = [], {}
    for r in rows.itertuples():
        if r.kind == "mark":
            events.append((r.label, "mark", r.t_unix, r.t_unix))
        elif r.kind == "start":
            open_spans.setdefault(r.label, []).append(r.t_unix)
        elif r.kind == "end":
            label = r.label.replace(" (auto-closed at quit)", "")
            if open_spans.get(label):
                events.append((label, "span", open_spans[label].pop(0), r.t_unix))
        elif r.kind == "info":
            for label, starts in open_spans.items():
                for t in starts:
                    events.append((label, "span", t, r.t_unix))
            open_spans = {}
    ev = pd.DataFrame(events, columns=["label", "kind", "t_start_unix", "t_end_unix"])
    ev = ev.sort_values("t_start_unix").reset_index(drop=True)
    ev["jd_start"] = ev["t_start_unix"] / 86400.0 + UNIX_EPOCH_JD
    ev["jd_end"] = ev["t_end_unix"] / 86400.0 + UNIX_EPOCH_JD
    ev["quiet"] = (ev["kind"] == "span") & ev["label"].str.lower().str.contains("|".join(QUIET_WORDS))
    return ev


def manual_events(rows):
    """Build the same events table by hand, e.g. from notes written on paper.

    rows: list of (label, start, end) where start/end are UTC strings like
    "2026-10-12 08:15:03" or Julian Dates; give end=None for an instant event.
    """
    def to_unix(v):
        if isinstance(v, (int, float)):
            return (v - UNIX_EPOCH_JD) * 86400.0
        return pd.Timestamp(v, tz="UTC").timestamp()
    data = []
    for label, start, end in rows:
        t0 = to_unix(start)
        t1 = t0 if end is None else to_unix(end)
        data.append({"label": label, "kind": "mark" if end is None else "span",
                     "t_start_unix": t0, "t_end_unix": t1})
    ev = pd.DataFrame(data)
    ev["jd_start"] = ev["t_start_unix"] / 86400.0 + UNIX_EPOCH_JD
    ev["jd_end"] = ev["t_end_unix"] / 86400.0 + UNIX_EPOCH_JD
    ev["quiet"] = (ev["kind"] == "span") & ev["label"].str.lower().str.contains("|".join(QUIET_WORDS))
    return ev.sort_values("t_start_unix").reset_index(drop=True)


# ---------------------------------------------------------------- time axis

def set_t0(df, events=None, t0="recording"):
    """Choose t = 0 and add seconds-since-t0 columns. Returns jd0, the Julian Date of t = 0.

    t0 = "recording"  first sensor sample (default)
         "activity"   first event in the activity log
         a number     a Julian Date you pick (e.g. 2461326.12345)
         a string     a UTC time, e.g. "2026-10-12 08:15:00"
    Adds df["t_s"], and events["t_start_s"], events["t_end_s"].
    """
    if t0 == "recording":
        jd0 = float(df["jd"].iloc[0])
    elif t0 == "activity":
        jd0 = float(events["jd_start"].min())
    elif isinstance(t0, (int, float)):
        jd0 = float(t0)
    else:
        jd0 = pd.Timestamp(t0, tz="UTC").timestamp() / 86400.0 + UNIX_EPOCH_JD
    t0_unix = (jd0 - UNIX_EPOCH_JD) * 86400.0
    # Subtract in unix seconds (same result as (jd - jd0) * 86400, with less rounding).
    df["t_s"] = df["t_unix"] - t0_unix
    if events is not None:
        events["t_start_s"] = events["t_start_unix"] - t0_unix
        events["t_end_s"] = events["t_end_unix"] - t0_unix
    return jd0


def describe_t0(jd0):
    utc = pd.Timestamp((jd0 - UNIX_EPOCH_JD) * 86400.0, unit="s", tz="UTC")
    return f"t = 0 at JD {jd0:.6f} ({utc:%Y-%m-%d %H:%M:%S.%f}"[:-3] + " UTC)"


# ---------------------------------------------------------------- motion signal

def add_motion(df, highpass_hz=0.5):
    """Remove gravity and slow tilt drift, leaving only vibration.

    Adds hx_g, hy_g, hz_g (high-passed acceleration in g) and amag_mg, the size of the
    vibration vector in milli-g. Each unbroken segment is filtered on its own.

    The filter runs forward in time only (causal), like a real-time detector. A forward-backward
    filter would smear a big jolt slightly backwards in time and make onsets look early.
    """
    sos = signal.butter(2, highpass_hz, btype="highpass", fs=RATE_HZ, output="sos")
    for col in ("hx_g", "hy_g", "hz_g"):
        df[col] = np.nan
    for _, idx in df.groupby("segment").groups.items():
        a = df.loc[idx, ["x_g", "y_g", "z_g"]].to_numpy(float)
        a = a - a.mean(axis=0)
        if len(a) > 1:
            zi = signal.sosfilt_zi(sos)[:, :, None] * a[0]  # start as if the first value had always been there
            a, _ = signal.sosfilt(sos, a, axis=0, zi=zi)
        df.loc[idx, ["hx_g", "hy_g", "hz_g"]] = a
    df["amag_mg"] = np.sqrt(df["hx_g"] ** 2 + df["hy_g"] ** 2 + df["hz_g"] ** 2) * 1000.0
    return df


def sta_lta(df, sta_s=0.2, lta_s=10.0, min_lta_s=2.0):
    """Classic STA/LTA trigger ratio on the vibration energy, per segment.

    Same idea as a seismic network's first-pass detector: short-term average energy divided
    by the long-term average just before it. Adds df["stalta"]. Right after the start of a
    segment (or a gap) the long-term window uses whatever history exists, once there is at
    least min_lta_s of it.
    """
    ns, nl, nmin = int(sta_s * RATE_HZ), int(lta_s * RATE_HZ), int(min_lta_s * RATE_HZ)
    out = np.full(len(df), np.nan)
    pos = 0
    for _, g in df.groupby("segment", sort=False):
        e = (g["amag_mg"].to_numpy() ** 2)
        c = np.concatenate([[0.0], np.cumsum(e)])
        n = len(e)
        r = np.full(n, np.nan)
        i = np.arange(nmin + ns, n + 1)  # window end (exclusive)
        if len(i):
            sta = (c[i] - c[i - ns]) / ns
            lta_start = np.maximum(i - ns - nl, 0)
            lta = (c[i - ns] - c[lta_start]) / (i - ns - lta_start)
            r[i - 1] = sta / np.maximum(lta, 1e-12)
        out[pos:pos + n] = r
        pos += n
    df["stalta"] = out
    return df


def triggers(df, on=4.0, off=1.5, min_gap_s=2.0):
    """Times (t_s) where the STA/LTA ratio first rises above `on`, after having fallen below `off`."""
    if "stalta" not in df:
        sta_lta(df)
    r = df["stalta"].to_numpy()
    t = df["t_s"].to_numpy()
    out, armed, last = [], True, -np.inf
    for k in range(len(r)):
        if np.isnan(r[k]):
            continue
        if armed and r[k] > on and t[k] - last >= min_gap_s:
            out.append(t[k])
            armed, last = False, t[k]
        elif not armed and r[k] < off:
            armed = True
    return pd.Series(out, name="trigger_t_s")


# ---------------------------------------------------------------- measuring events

def _window(df, t1, t2):
    return df[(df["t_s"] >= t1) & (df["t_s"] <= t2)]


def baseline_rms(df, events, mark_pad_s=(1.0, 5.0)):
    """Background vibration level in milli-g (RMS of amag_mg).

    Uses the spans you labelled 'quiet'/'baseline'. With none, uses the median 1-second RMS of
    everything outside your logged events.
    """
    quiet = events[events["quiet"]]
    if len(quiet):
        parts = [_window(df, r.t_start_s, r.t_end_s)["amag_mg"] for r in quiet.itertuples()]
        a = pd.concat(parts).to_numpy()
        return float(np.sqrt(np.mean(a ** 2))), "quiet spans"
    keep = np.ones(len(df), bool)
    t = df["t_s"].to_numpy()
    for r in events.itertuples():
        keep &= ~((t >= r.t_start_s - mark_pad_s[0]) & (t <= r.t_end_s + mark_pad_s[1]))
    sec = np.floor(t[keep]).astype(int)
    rms = pd.Series(df["amag_mg"].to_numpy()[keep] ** 2).groupby(sec).mean() ** 0.5
    return float(rms.median()), "median 1 s RMS outside events"


def event_table(df, events, before_s=1.0, after_s=4.0, trig_on=4.0):
    """One row per logged event: how strongly the sensor saw it.

    Window: the whole span for 'span' events; from `before_s` before to `after_s` after for
    'mark' events (you press Enter a little before or after the real moment).

    Columns:
      peak_mg         largest vibration in the window (milli-g)
      rms_mg          average vibration level in the window
      peak_x_bg       peak divided by background RMS: how far it stands out
      snr_db          20*log10(rms / background RMS)
      main_axis       axis with the most energy (x, y or z)
      dominant_hz     strongest frequency in the window
      sta_lta_max     highest STA/LTA ratio in the window
      would_trigger   True if a basic STA/LTA detector (ratio > trig_on) fires: i.e. this
                      activity would be a FALSE POSITIVE for an earthquake detector that
                      only looks at amplitude
      onset_lag_s     for marks: detected onset minus the time you logged (negative = you
                      logged it late). The median over sync taps / jumps is your reaction delay.
    """
    if "stalta" not in df:
        sta_lta(df)
    bg, how = baseline_rms(df, events)
    rows = []
    for r in events.itertuples():
        if r.kind == "span":
            w = _window(df, r.t_start_s, r.t_end_s)
        else:
            w = _window(df, r.t_start_s - before_s, r.t_start_s + after_s)
        row = {"label": r.label, "kind": r.kind, "t_start_s": round(r.t_start_s, 2),
               "duration_s": round(r.t_end_s - r.t_start_s, 2), "samples": len(w)}
        if len(w) < 10:
            rows.append(row)  # no sensor data at this time (gap, or log outside the recording)
            continue
        a = w["amag_mg"].to_numpy()
        rms = float(np.sqrt(np.mean(a ** 2)))
        energy = {ax: float(np.sum(w[f"h{ax}_g"] ** 2)) for ax in "xyz"}
        main = max(energy, key=energy.get)
        f, p = signal.welch(w[f"h{main}_g"].to_numpy(), fs=RATE_HZ, nperseg=min(len(w), 256))
        p[f < 0.5] = 0  # ignore what the high-pass already removed
        sl = w["stalta"].to_numpy()
        row.update({
            "peak_mg": round(float(a.max()), 2),
            "rms_mg": round(rms, 2),
            "peak_x_bg": round(float(a.max()) / bg, 1),
            "snr_db": round(20 * np.log10(rms / bg), 1),
            "main_axis": main,
            "dominant_hz": round(float(f[np.argmax(p)]), 1),
            "sta_lta_max": round(float(np.nanmax(sl)), 1) if np.isfinite(sl).any() else np.nan,
        })
        row["would_trigger"] = bool(row["sta_lta_max"] > trig_on) if np.isfinite(row["sta_lta_max"]) else False
        if r.kind == "mark":
            above = w[w["stalta"] > trig_on]
            row["onset_lag_s"] = round(float(above["t_s"].iloc[0] - r.t_start_s), 2) if len(above) else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs["background_rms_mg"] = bg
    table.attrs["background_from"] = how
    return table


def reaction_delay(table, labels=("sync tap", "jump")):
    """Median onset lag over the sync taps (and jumps): how far your logged times are off.

    Positive means the vibration came after you pressed Enter (guided mode: you reacted to 'NOW'
    late, as expected). Subtract it from logged mark times if you want them sharper.
    """
    m = table[(table["kind"] == "mark")
              & table["label"].str.lower().str.contains("|".join(labels))
              & table["onset_lag_s"].notna()]
    if not len(m):
        return np.nan
    return float(m["onset_lag_s"].median())


def unexplained_triggers(df, events, pad_s=(2.0, 5.0), on=4.0):
    """STA/LTA triggers that don't fall inside any logged event: things you didn't write down.

    These are what to investigate next (a truck outside? a fridge compressor?).
    """
    trig = triggers(df, on=on)
    inside = np.zeros(len(trig), bool)
    for r in events[~events["quiet"]].itertuples():
        inside |= (trig >= r.t_start_s - pad_s[0]).to_numpy() & (trig <= r.t_end_s + pad_s[1]).to_numpy()
    out = trig[~inside].to_frame()
    if len(out):
        idx = np.searchsorted(df["t_s"].to_numpy(), out["trigger_t_s"].to_numpy())
        idx = np.clip(idx, 0, len(df) - 1)
        out["jd"] = [f"{v:.6f}" for v in df["jd"].to_numpy()[idx]]  # text, so all digits show
        out["time_utc"] = df["time_utc"].to_numpy()[idx]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- plots

def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=SHADE, lw=0.5)
    ax.set_axisbelow(True)


def _short(label, n=28):
    """Text before ' - ' (the instructions part of a guided step), cut to n characters."""
    label = label.split(" - ")[0]
    return label if len(label) <= n else label[:n - 1] + "…"


def _draw_events(ax, events, label_y=None, t_min=-np.inf, t_max=np.inf, labels=True):
    for r in events.itertuples():
        if r.t_end_s < t_min or r.t_start_s > t_max:
            continue
        if r.kind == "span":
            if r.quiet:
                continue
            ax.axvspan(r.t_start_s, r.t_end_s, color=SHADE, alpha=0.6, lw=0, zorder=0)
        else:
            ax.axvline(r.t_start_s, color=INK, lw=0.8, ls="--", zorder=3)
        if labels and label_y is not None:
            ax.text(r.t_start_s, label_y, " " + _short(r.label), rotation=90, va="top", ha="left",
                    fontsize=7, color=INK, clip_on=True)


def plot_overview(df, events, jd0, x_unit="s", step=1):
    """Whole recording on the t-since-t0 axis: x, y, z (g) and vibration size, events on top.

    Grey bands = logged spans, dashed lines = instant events. step=10 plots every 10th
    sample for very long runs (the vibration panel still uses every sample's peak).
    """
    import matplotlib.pyplot as plt
    k = {"s": 1.0, "min": 60.0, "h": 3600.0}[x_unit]
    d = df.iloc[::step]
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(13, 9),
                             gridspec_kw={"height_ratios": [1, 1, 1, 1.4]})
    # A NaN row after each segment stops the line from bridging data gaps.
    breaks = d[d["segment"].diff().shift(-1).fillna(0) != 0].assign(**{f"{a}_g": np.nan for a in "xyz"})
    d = pd.concat([d, breaks]).sort_values(["t_s"], kind="stable")
    for ax, axis in zip(axes[:3], "xyz"):
        ax.plot(d["t_s"] / k, d[f"{axis}_g"], color=AXIS_COLOR[axis], lw=0.6)
        ax.set_ylabel(f"{axis} (g)", color=INK)
        _style(ax)
        _draw_events(ax, _scaled(events, k), labels=False)
    ax = axes[3]
    # Peak per 0.25 s keeps short impacts visible even when the run is hours long.
    bins = np.floor(df["t_s"] / 0.25)
    pk = df.groupby(bins)["amag_mg"].max()
    ax.plot(pk.index * 0.25 / k, pk.to_numpy(), color=INK, lw=0.7)
    ax.set_ylabel("vibration (mg)\n0.25 s peak", color=INK)
    ax.set_xlabel(f"time since t = 0 ({x_unit})", color=INK)
    _style(ax)
    top = float(pk.max()) if len(pk) else 1.0
    ax.set_ylim(0, top * 1.6)
    _draw_events(ax, _scaled(events, k), label_y=top * 1.58)
    fig.suptitle(describe_t0(jd0), x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def _scaled(events, k):
    e = events.copy()
    e["t_start_s"] = e["t_start_s"] / k
    e["t_end_s"] = e["t_end_s"] / k
    return e


def plot_events(df, events, before_s=3.0, after_s=6.0, cols=3, include_quiet=False, same_scale=True):
    """A small zoomed plot of each logged event (x, y, z vibration in milli-g).

    same_scale=True puts every panel on one y-scale so sizes compare honestly; set False to
    see the shape of small events.
    """
    import matplotlib.pyplot as plt
    ev = events if include_quiet else events[~events["quiet"]]
    if not len(ev):
        print("no events to plot")
        return None
    rows = int(np.ceil(len(ev) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 2.4 * rows), squeeze=False)
    ymax = 0
    for ax, r in zip(axes.flat, ev.itertuples()):
        t1 = r.t_start_s - before_s
        t2 = (r.t_end_s if r.kind == "span" else r.t_start_s) + after_s
        w = _window(df, t1, t2)
        for axis in "xyz":
            ax.plot(w["t_s"] - r.t_start_s, w[f"h{axis}_g"] * 1000, color=AXIS_COLOR[axis], lw=0.6,
                    label=axis)
        if len(w):
            ymax = max(ymax, float(np.nanmax(np.abs(w[["hx_g", "hy_g", "hz_g"]].to_numpy()))) * 1000)
        if r.kind == "span":
            ax.axvspan(0, r.t_end_s - r.t_start_s, color=SHADE, alpha=0.6, lw=0, zorder=0)
        else:
            ax.axvline(0, color=INK, lw=0.8, ls="--")
        ax.set_title(f"{_short(r.label, 40)}\n(t = {r.t_start_s:.1f} s)", fontsize=8, color=INK)
        _style(ax)
    for ax in axes.flat[:len(ev)] if same_scale else []:
        ax.set_ylim(-ymax * 1.1, ymax * 1.1)
    for ax in axes.flat[len(ev):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=7, frameon=False, ncol=3, loc="upper right")
    fig.supxlabel("seconds from the logged time", fontsize=9, color=INK)
    fig.supylabel("vibration (milli-g)", fontsize=9, color=INK)
    fig.tight_layout()
    return fig


def plot_impacts(table):
    """Horizontal bars: how far each kind of activity stands out from the background.

    Repeats of the same label are averaged; the dot marks the strongest single repeat.
    """
    import matplotlib.pyplot as plt
    t = table[(table["kind"] == "mark") | ~table["label"].str.lower().str.contains("|".join(QUIET_WORDS))]
    t = t.dropna(subset=["peak_x_bg"])
    if not len(t):
        print("nothing to plot")
        return None
    g = t.groupby("label")["peak_x_bg"].agg(["mean", "max", "count"]).sort_values("mean")
    trig = t.groupby("label")["would_trigger"].mean().reindex(g.index)
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(g) + 1.4))
    y = np.arange(len(g))
    ax.barh(y, g["mean"], color=AXIS_COLOR["x"], height=0.6)
    ax.plot(g["max"], y, "o", color=INK, ms=4)
    ax.axvline(1, color=MUTED, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{_short(lab, 40)} (n={int(n)}){'  - triggers' if tr > 0 else ''}"
                        for lab, n, tr in zip(g.index, g["count"], trig)], fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel(f"peak vibration / background RMS ({table.attrs.get('background_rms_mg', float('nan')):.2f} mg)"
                  "   bar = mean, dot = max", fontsize=8, color=INK)
    _style(ax)
    ax.grid(axis="x", color=SHADE, lw=0.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
