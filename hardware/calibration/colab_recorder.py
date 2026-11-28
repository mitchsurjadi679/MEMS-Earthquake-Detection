"""colab_recorder.py - record a trial run from Google Colab.

Shows a panel in the notebook that
  - reads the Arduino straight from the USB port through the browser (Web Serial: Chrome or
    Edge on a computer; Safari and Firefox don't have it),
  - has buttons to log what you're doing (instant events, things that last, or a guided trial),
  - saves both to files on the Colab runtime (or Google Drive) in the same formats as
    quakelog.py and activity_log.py, so read_logs.load() and calibrate.py read them unchanged.

Every time (sensor samples and activities) is taken from the same clock: your computer's, in
the browser. So they line up exactly, with no clock correction needed.

    import colab_recorder
    rec = colab_recorder.start(data_dir="/content/quake_data",
                               activity_dir="/content/quake_activity", station="TRIAL")

Only works inside Google Colab (it uses google.colab.output to pass data from the browser
to Python).
"""

import json
import os
import uuid
from datetime import datetime, timezone

from IPython.display import HTML, JSON, display

UNIX_EPOCH_JD = 2440587.5
SCALE_G_PER_COUNT = 0.0039


class Recorder:
    """Python side: receives batches from the browser panel and writes them to disk."""

    def __init__(self, data_dir, activity_dir, station):
        self.data_dir, self.activity_dir, self.station = data_dir, activity_dir, station
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(activity_dir, exist_ok=True)
        with open(os.path.join(data_dir, "station.json"), "w") as f:
            json.dump({
                "station": station,
                "sensor": "ADXL345 via Arduino Uno or ESP32, recorded in Colab (Web Serial)",
                "sample_rate_hz": 100,
                "range_g": 16,
                "scale_g_per_count": SCALE_G_PER_COUNT,
                "columns": ["pi_time_unix", "seq", "x", "y", "z"],
                "time": "pi_time_unix is UTC seconds since 1970 when the browser received the sample",
            }, f, indent=2)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.activity_path = os.path.join(activity_dir, f"activity_{stamp}.csv")
        with open(self.activity_path, "w") as f:
            f.write("t_unix,jd,t_rel_s,kind,label\n")
        self.sample_path = None
        self._f = None
        self._hour = None
        self.samples_saved = 0

    def _open_for(self, t):
        dt = datetime.fromtimestamp(t, tz=timezone.utc)
        hour = dt.strftime("%Y%m%dT%H")
        if hour == self._hour:
            return
        if self._f:
            self._f.close()
        day_dir = os.path.join(self.data_dir, dt.strftime("%Y-%m-%d"))
        os.makedirs(day_dir, exist_ok=True)
        # One file per UTC hour, named like quakelog.py's files.
        self.sample_path = os.path.join(day_dir, f"{self.station}_{dt.strftime('%Y%m%dT%H%M%S')}Z.csv")
        self._f = open(self.sample_path, "w")
        self._f.write("pi_time_unix,seq,x,y,z\n")
        self._hour = hour

    def on_samples(self, rows):
        for t, seq, x, y, z in rows:
            t = float(t)
            self._open_for(t)
            self._f.write(f"{t:.3f},{int(seq)},{int(x)},{int(y)},{int(z)}\n")
        if self._f:
            self._f.flush()
        self.samples_saved += len(rows)
        return JSON({"saved": self.samples_saved, "file": self.sample_path})

    def on_activity(self, rows):
        with open(self.activity_path, "a") as f:
            for t, kind, label, t_rel in rows:
                t = float(t)
                label = str(label).replace('"', "'")
                f.write(f'{t:.3f},{t / 86400.0 + UNIX_EPOCH_JD:.8f},{float(t_rel):.3f},{kind},"{label}"\n')
        return JSON({"file": self.activity_path})

    def on_status(self, lines):
        with open(os.path.join(self.data_dir, "events.log"), "a") as f:
            for t, msg in lines:
                iso = datetime.fromtimestamp(float(t), tz=timezone.utc).isoformat(timespec="milliseconds")
                f.write(f"{iso} {msg}\n")
        return JSON({"ok": True})

    def on_close(self):
        if self._f:
            self._f.close()
            self._f = None
            self._hour = None
        return JSON({"ok": True})


def parse_protocol(text):
    """Guided-trial steps, one per line: 'span, seconds, label' or 'mark, seconds, label'.

    span = something that lasts (logs a start, counts down, logs an end)
    mark = an instant (counts 3-2-1, logs NOW, then waits `seconds` for things to settle)
    """
    steps = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",", 2)]
        if len(parts) != 3 or parts[0] not in ("span", "mark"):
            raise ValueError(f"protocol line {n} not understood: {raw!r} "
                             "(expected 'span, seconds, label' or 'mark, seconds, label')")
        steps.append((parts[0], float(parts[1]), parts[2]))
    return steps


def start(data_dir="/content/quake_data", activity_dir="/content/quake_activity", station="TRIAL",
          presets=None, protocol=None):
    """Show the recorder panel.

    protocol: the guided trial, as text (see parse_protocol) or a list of (kind, seconds, label).
    """
    from google.colab import output

    if isinstance(protocol, str):
        protocol = parse_protocol(protocol)

    if os.path.abspath(activity_dir).startswith(os.path.abspath(data_dir) + os.sep):
        raise ValueError("keep activity_dir outside data_dir: read_logs.load() reads every CSV in data_dir")
    rec = Recorder(data_dir, activity_dir, station)
    output.register_callback("quake.samples", rec.on_samples)
    output.register_callback("quake.activity", rec.on_activity)
    output.register_callback("quake.status", rec.on_status)
    output.register_callback("quake.close", rec.on_close)
    cfg = {
        "id": "qr" + uuid.uuid4().hex[:8],
        "presets": list(presets or []),
        "protocol": [list(p) for p in (protocol or [])],
        "station": station,
    }
    display(HTML(PAGE.replace("__ID__", cfg["id"]).replace("__CONFIG__", json.dumps(cfg))))
    print(f"Sensor data  -> {data_dir}/<date>/{station}_<time>Z.csv")
    print(f"Activity log -> {rec.activity_path}")
    return rec


PAGE = r"""
<div id="__ID__" class="qr">
<style>
  #__ID__ { font: 14px/1.4 system-ui, -apple-system, Segoe UI, sans-serif; color: #0b0b0b;
            background: #fcfcfb; border: 1px solid #d9d8d3; border-radius: 10px; padding: 14px;
            max-width: 900px; }
  #__ID__ h4 { margin: 14px 0 6px; font-size: 14px; }
  #__ID__ button { font: inherit; padding: 5px 10px; margin: 2px 4px 2px 0; border-radius: 6px;
            border: 1px solid #b9b8b2; background: #fff; color: #0b0b0b; cursor: pointer; }
  #__ID__ button:hover { background: #f0efec; }
  #__ID__ button.primary { background: #2a78d6; border-color: #2a78d6; color: #fff; }
  #__ID__ button.danger { border-color: #e34948; color: #b42f2e; }
  #__ID__ button:disabled { opacity: .45; cursor: default; }
  #__ID__ input[type=text] { font: inherit; padding: 5px 8px; width: 280px; border-radius: 6px;
            border: 1px solid #b9b8b2; }
  #__ID__ .muted { color: #52514e; font-size: 12px; }
  #__ID__ .warn { color: #b42f2e; }
  #__ID__ .ok { color: #08703f; }
  #__ID__ .grid { display: grid; grid-template-columns: auto 1fr; gap: 2px 12px; margin-top: 6px; }
  #__ID__ .mono { font-family: ui-monospace, Menlo, monospace; font-size: 12px; }
  #__ID__ canvas { width: 100%; height: 70px; background: #fff; border: 1px solid #e6e5e0;
            border-radius: 6px; margin-top: 6px; }
  #__ID__ .guide { font-size: 22px; font-weight: 600; margin: 8px 0; min-height: 30px; }
  #__ID__ .count { font-size: 40px; font-weight: 700; color: #2a78d6; min-height: 48px; }
  #__ID__ .log { max-height: 160px; overflow: auto; background: #fff; border: 1px solid #e6e5e0;
            border-radius: 6px; padding: 6px; margin-top: 6px; }
  #__ID__ .openspan { display: inline-block; background: #e6e5e0; border-radius: 6px;
            padding: 2px 4px 2px 8px; margin: 2px 6px 2px 0; }
</style>

<div><b>Trial recorder</b> <span class="muted">station <span data-k="station"></span> ·
  t = 0 (recorder start) <span data-k="t0" class="mono"></span></span></div>

<h4>1. Sensor</h4>
<button class="primary" data-k="connect">Connect Arduino (USB)</button>
<span data-k="sstatus" class="muted">not connected</span>
<div class="grid mono">
  <span>rate</span><span data-k="rate">-</span>
  <span>samples</span><span data-k="samples">0 received, 0 saved</span>
  <span>missing</span><span data-k="missing">0</span>
  <span>latest</span><span data-k="latest">-</span>
</div>
<canvas data-k="canvas" width="860" height="70"></canvas>
<div class="muted">vibration, last 10 s (gravity removed) · top of scale <span data-k="top">-</span> mg ·
  stomp next to the sensor and a spike should appear on the right</div>

<h4>2. What you're doing</h4>
<div data-k="presets"></div>
<div style="margin-top:6px">
  <input type="text" data-k="txt" placeholder="type what's happening, e.g. truck outside">
  <button data-k="mark">Mark now</button>
  <button data-k="start">Start (lasts a while)</button>
</div>
<div data-k="open" style="margin-top:6px"></div>
<div style="margin-top:8px">
  <button data-k="guided">Run guided trial</button>
  <button data-k="abort" disabled>Stop guided trial</button>
  <span data-k="gstatus" class="muted"></span>
</div>
<div data-k="guide" class="guide"></div>
<div data-k="count" class="count"></div>

<h4>3. Finish</h4>
<button class="danger" data-k="stop">Stop and save</button>
<button data-k="download">Download a backup copy</button>
<span data-k="fstatus" class="muted"></span>
<div data-k="log" class="log mono"></div>
</div>

<script>
(() => {
const CFG = __CONFIG__;
const root = document.getElementById(CFG.id);
const el = k => root.querySelector(`[data-k="${k}"]`);
// Every time comes from this one clock (your computer's), so sensor and activity times line up.
const now = () => (performance.timeOrigin + performance.now()) / 1000;
const jd = t => t / 86400 + 2440587.5;
const T0 = now();
const SCALE_MG = 3.9;  // 1 count = 0.0039 g = 3.9 mg

const hasKernel = !!(window.google && google.colab && google.colab.kernel &&
                     google.colab.kernel.invokeFunction);
const call = (name, args) => hasKernel
  ? google.colab.kernel.invokeFunction(name, args, {})
  : Promise.reject(new Error("no link to Python"));
const resultJSON = r => (r && r.data && r.data["application/json"]) || {};

el("station").textContent = CFG.station;
el("t0").textContent = `JD ${jd(T0).toFixed(6)} (${new Date(T0 * 1000).toISOString().replace("T", " ").slice(0, 19)} UTC)`;

// ---------------------------------------------------------------- log panel
function logLine(text, cls) {
  const d = document.createElement("div");
  d.textContent = text;
  if (cls) d.className = cls;
  el("log").prepend(d);
  while (el("log").childNodes.length > 200) el("log").lastChild.remove();
}

// ---------------------------------------------------------------- sending to Python
let samplePending = [], actPending = [], statusPending = [], sending = false, linkOk = null;
const allSamples = [], allActs = [];  // kept in the browser for the backup download
let received = 0, saved = 0;

async function flush() {
  if (sending) return;
  sending = true;
  try {
    if (statusPending.length) { const b = statusPending; statusPending = [];
      try { await call("quake.status", [b]); } catch (e) { statusPending = b.concat(statusPending); throw e; } }
    if (actPending.length) { const b = actPending; actPending = [];
      try { await call("quake.activity", [b]); } catch (e) { actPending = b.concat(actPending); throw e; } }
    if (samplePending.length) { const b = samplePending; samplePending = [];
      try { const r = resultJSON(await call("quake.samples", [b])); saved = r.saved ?? saved + b.length; }
      catch (e) { samplePending = b.concat(samplePending); throw e; } }
    if (linkOk !== true) { linkOk = true; el("fstatus").textContent = "saving to the Colab runtime"; el("fstatus").className = "ok"; }
  } catch (e) {
    if (linkOk !== false) {
      linkOk = false;
      el("fstatus").textContent = "can't reach Python right now (busy running another cell?), keeping data here and retrying";
      el("fstatus").className = "warn";
    }
  } finally { sending = false; }
}
setInterval(flush, 1000);
function status(msg) { const t = now(); statusPending.push([t.toFixed(3), msg]); logLine(`${fmtRel(t)}  ${msg}`, "muted"); }

// ---------------------------------------------------------------- activities
const fmtRel = t => `${(t - T0).toFixed(2).padStart(8)} s`;
const openSpans = [];
function logAct(kind, label, t) {
  t = t ?? now();
  const row = [t.toFixed(3), kind, label, (t - T0).toFixed(3)];
  actPending.push(row); allActs.push(row);
  const sym = { mark: "*", start: "+", end: "-", info: "i" }[kind];
  logLine(`${fmtRel(t)}  ${sym} ${label}`);
  flush();
  return t;
}
function renderOpen() {
  const box = el("open"); box.innerHTML = "";
  if (!openSpans.length) return;
  box.append("Going on now: ");
  openSpans.forEach(label => {
    const s = document.createElement("span"); s.className = "openspan"; s.textContent = label + " ";
    const b = document.createElement("button"); b.textContent = "End";
    b.onclick = () => endSpan(label);
    s.append(b); box.append(s);
  });
}
function startSpan(label, t) { openSpans.push(label); logAct("start", label, t); renderOpen(); }
function endSpan(label, t) {
  const i = openSpans.indexOf(label); if (i < 0) return;
  openSpans.splice(i, 1); logAct("end", label, t); renderOpen();
}
logAct("info", "recorder started", T0);

CFG.presets.forEach(label => {
  const b = document.createElement("button"); b.textContent = label;
  b.onclick = () => logAct("mark", label, now());  // time of the click
  el("presets").append(b);
});
el("mark").onclick = () => { const t = now(); const v = el("txt").value.trim(); if (v) { logAct("mark", v, t); el("txt").value = ""; } };
el("start").onclick = () => { const t = now(); const v = el("txt").value.trim(); if (v) { startSpan(v, t); el("txt").value = ""; } };
el("txt").addEventListener("keydown", e => { if (e.key === "Enter") el("mark").click(); });

// ---------------------------------------------------------------- guided trial
let audio = null, guideAbort = false;
function beep(freq, secs) {
  try {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const o = audio.createOscillator(), g = audio.createGain();
    o.frequency.value = freq; g.gain.value = 0.15; o.connect(g); g.connect(audio.destination);
    o.start(); o.stop(audio.currentTime + secs);
  } catch (e) { /* no sound is fine */ }
}
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function waitUntil(tEnd, tick) {
  while (!guideAbort) {
    const left = tEnd - now();
    if (left <= 0) return;
    if (tick) tick(left);
    await sleep(Math.min(100, left * 1000));
  }
}
async function runGuided() {
  const steps = CFG.protocol;
  if (!steps.length) return;
  guideAbort = false; el("guided").disabled = true; el("abort").disabled = false;
  if (received === 0) logLine("note: no sensor data yet - connect the Arduino first if you want it recorded", "warn");
  beep(660, 0.05);
  for (let i = 0; i < steps.length && !guideAbort; i++) {
    const [kind, secs, label] = steps[i];
    el("gstatus").textContent = `step ${i + 1} of ${steps.length}`;
    el("guide").textContent = label;
    if (kind === "span") {
      const t = now(); startSpan(label, t);
      await waitUntil(t + secs, left => el("count").textContent = `${left.toFixed(1)} s`);
      endSpan(label, now());
    } else {
      for (const c of ["3", "2", "1"]) {
        if (guideAbort) break;
        el("count").textContent = c; beep(440, 0.08); await waitUntil(now() + 1);
      }
      if (guideAbort) break;
      el("count").textContent = "NOW"; beep(880, 0.25);
      const t = logAct("mark", label, now());
      await waitUntil(t + Math.max(secs, 0.5), left => el("count").textContent = left > secs - 1 ? "NOW" : `hold still ${left.toFixed(1)} s`);
    }
  }
  [...openSpans].forEach(l => endSpan(l, now()));
  el("guide").textContent = guideAbort ? "Guided trial stopped." : "Guided trial finished.";
  el("count").textContent = ""; el("gstatus").textContent = "";
  el("guided").disabled = false; el("abort").disabled = true;
}
el("guided").onclick = () => { beep(1, 0.01); runGuided(); };
el("abort").onclick = () => { guideAbort = true; };

// ---------------------------------------------------------------- sensor (Web Serial)
let port = null, reader = null, wantSensor = false;
let lastSeq = null, missing = 0, bad = 0, rateCount = 0;
let latest = null;
const N = 1000, vib = new Float32Array(N); let vibPos = 0;
let ema = null;

function setS(text, cls) { el("sstatus").textContent = text; el("sstatus").className = cls || "muted"; }

function handleLine(line, t) {
  if (!line) return;
  if (line.startsWith("#")) {
    status("arduino: " + line.slice(1).trim());
    if (line.startsWith("#QUAKELOG")) lastSeq = null;  // the board restarted its counter
    if (line.startsWith("#ERROR")) setS(line.slice(1).trim() + " (check the wiring)", "warn");
    return;
  }
  const p = line.split(",");
  if (p.length !== 4 || p.some(v => !/^-?\d+$/.test(v))) { bad++; return; }
  const [seq, x, y, z] = p.map(Number);
  if (lastSeq !== null && seq !== lastSeq + 1) {
    if (seq > lastSeq) { missing += seq - lastSeq - 1; status(`gap: ${seq - lastSeq - 1} samples missing after seq ${lastSeq}`); }
    else status(`seq went from ${lastSeq} to ${seq} (Arduino restarted)`);
  }
  lastSeq = seq;
  const row = [t.toFixed(3), seq, x, y, z];
  samplePending.push(row); allSamples.push(row);
  received++; rateCount++; latest = [x, y, z];
  // Vibration trace: subtract a slow running average (about 5 s) to remove gravity.
  if (!ema) ema = [x, y, z];
  for (let k = 0; k < 3; k++) ema[k] += 0.002 * (latest[k] - ema[k]);
  vib[vibPos] = Math.hypot(x - ema[0], y - ema[1], z - ema[2]) * SCALE_MG;
  vibPos = (vibPos + 1) % N;
}

async function readLoop() {
  const dec = new TextDecoder();
  let buf = "";
  while (wantSensor && port && port.readable) {
    reader = port.readable.getReader();
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        const t = now();  // receive time of this chunk
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n")) >= 0) {
          handleLine(buf.slice(0, i).trim(), t);
          buf = buf.slice(i + 1);
        }
      }
    } catch (e) {
      if (wantSensor) status("serial read error: " + e.message);
    } finally {
      try { reader.releaseLock(); } catch (e) {}
      reader = null;
    }
  }
}

async function openPort(p) {
  port = p;
  await port.open({ baudRate: 115200, bufferSize: 65536 });
  // Release DTR/RTS: on many ESP32 boards these hold the chip in reset. The Uno restarts on
  // open either way, then prints its #QUAKELOG header.
  try { await port.setSignals({ dataTerminalReady: false, requestToSend: false }); } catch (e) {}
  wantSensor = true; lastSeq = null;
  setS("connected, waiting for data...", "ok");
  status("serial opened");
  el("connect").textContent = "Disconnect";
  readLoop();
}

async function closePort() {
  wantSensor = false;
  try { if (reader) await reader.cancel(); } catch (e) {}
  try { if (port) await port.close(); } catch (e) {}
  el("connect").textContent = "Connect Arduino (USB)";
  setS("disconnected");
  status("serial closed");
}

el("connect").onclick = async () => {
  if (wantSensor) { await closePort(); return; }
  if (!("serial" in navigator)) {
    setS("This browser can't open USB ports. Use Chrome or Edge on a computer, or record with quakelog.py in Terminal and use this panel for the activity buttons only.", "warn");
    return;
  }
  let p;
  try {
    p = await navigator.serial.requestPort();
  } catch (e) {
    if (e.name === "SecurityError") {
      setS("Colab blocked USB access from this cell. Record the sensor with quakelog.py in Terminal instead; the activity buttons below still work and use the same computer clock.", "warn");
    } else {
      setS("no port chosen", "muted");
    }
    return;
  }
  try { await openPort(p); }
  catch (e) { setS("couldn't open the port: " + e.message + " (is Serial Monitor or quakelog.py still using it?)", "warn"); }
};

if ("serial" in navigator) {
  navigator.serial.addEventListener("disconnect", e => {
    if (port && e.target === port && wantSensor) { setS("USB unplugged - plug it back in and it reconnects", "warn"); status("USB disconnected"); }
  });
  navigator.serial.addEventListener("connect", async e => {
    if (port && e.target === port && wantSensor) {
      try { await openPort(port); status("USB reconnected"); } catch (err) { setS("reconnect failed: " + err.message, "warn"); }
    }
  });
}

// ---------------------------------------------------------------- live display
const cv = el("canvas"), cx = cv.getContext("2d");
let lastStatAt = now();
setInterval(() => {
  const t = now(), dt = t - lastStatAt; lastStatAt = t;
  const rate = rateCount / dt; rateCount = 0;
  if (wantSensor) {
    el("rate").textContent = `${rate.toFixed(1)} Hz` + (received && rate < 95 ? "  (expected 100)" : "");
    if (received) setS(rate > 90 ? "recording" : "connected, data slow or stopped", rate > 90 ? "ok" : "warn");
  }
  el("samples").textContent = `${received.toLocaleString()} received, ${saved.toLocaleString()} saved` + (bad ? `, ${bad} unreadable lines` : "");
  el("missing").textContent = String(missing);
  if (latest) el("latest").textContent = latest.map((v, k) => `${"xyz"[k]} ${(v * 0.0039 >= 0 ? "+" : "")}${(v * 0.0039).toFixed(3)} g`).join("   ");
  // trace
  const W = cv.width, H = cv.height;
  let top = 20; for (let i = 0; i < N; i++) top = Math.max(top, vib[i]);
  cx.clearRect(0, 0, W, H);
  cx.strokeStyle = "#0b0b0b"; cx.lineWidth = 1; cx.beginPath();
  for (let i = 0; i < N; i++) {
    const v = vib[(vibPos + i) % N], px = i / (N - 1) * W, py = H - 2 - v / top * (H - 6);
    i ? cx.lineTo(px, py) : cx.moveTo(px, py);
  }
  cx.stroke();
  el("top").textContent = top.toFixed(0);
}, 500);

// ---------------------------------------------------------------- finish
el("stop").onclick = async () => {
  guideAbort = true;
  [...openSpans].forEach(l => { openSpans.splice(openSpans.indexOf(l), 1); logAct("end", l + " (auto-closed at quit)"); });
  renderOpen();
  if (wantSensor) await closePort();
  logAct("info", "recorder stopped");
  for (let k = 0; k < 20 && (samplePending.length || actPending.length || statusPending.length); k++) { await flush(); await sleep(300); }
  try { await call("quake.close", []); } catch (e) {}
  const left = samplePending.length + actPending.length;
  el("fstatus").textContent = left ? `${left} rows not saved to Python yet - use "Download a backup copy"` : "all saved. Run the next cell.";
  el("fstatus").className = left ? "warn" : "ok";
  ["connect", "guided", "mark", "start", "stop"].forEach(k => el(k).disabled = true);
  root.querySelectorAll('[data-k="presets"] button').forEach(b => b.disabled = true);
};

function download(name, text) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  a.download = name; document.body.append(a); a.click(); a.remove();
}
el("download").onclick = () => {
  const stamp = new Date(T0 * 1000).toISOString().replace(/[-:]/g, "").slice(0, 15) + "Z";
  download(`${CFG.station}_${stamp}.csv`, "pi_time_unix,seq,x,y,z\n" + allSamples.map(r => r.join(",")).join("\n") + "\n");
  download(`activity_${stamp}.csv`, "t_unix,jd,t_rel_s,kind,label\n" + allActs.map(([t, k, l, rel]) =>
    `${t},${jd(+t).toFixed(8)},${rel},${k},"${String(l).replace(/"/g, "'")}"`).join("\n") + "\n");
};
})();
</script>
"""
