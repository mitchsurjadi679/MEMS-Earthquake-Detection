# Quakelog: continuous ADXL345 logging, Arduino Uno or ESP32 → Raspberry Pi

The ADXL345 samples at a fixed **100 Hz**, the same rate as STEAD. It runs in full
resolution at ±16 g, the same range as your earlier tests. At this setting each count is
0.0039 g, the same step as ±2 g, so you lose no sensitivity and the readings never clip.
The board streams every sample over its USB cable to the Pi. The same sketch runs on the
Uno and on the ESP32. The Pi writes one CSV file per hour and gzips it, so you can copy the
files to your computer and open them with pandas.

```
ADXL345 ──I2C──> Uno or ESP32 ──USB cable (data + power)──> Raspberry Pi ──> ~/quake_data/*.csv.gz
```

## Folder contents

| File | Runs on | What it does |
|---|---|---|
| `arduino/quakelog_adxl345/quakelog_adxl345.ino` | Uno or ESP32 | Reads the sensor and prints `seq,x,y,z` lines |
| `pi/quakelog.py` | Raspberry Pi | Saves those lines to hourly files and recovers from disconnects |
| `pi/quakewatch.py` | Raspberry Pi | Live status screen: shows it's collecting, the latest readings, and any errors |
| `pi/install.sh` | Raspberry Pi | Sets the logger up to start on boot and restart if it crashes |
| `computer/read_logs.py` | Your computer | Loads the files into pandas and cuts STEAD-shaped 60 s windows |

## Choices I made (easy to change)

- **USB between Uno and Pi.** The Pi powers the Uno through the same cable, so there are
  no batteries to swap and no 5 V/3.3 V level shifting.
- **100 Hz using the sensor's own clock, ±16 g.** Your earlier code used `delay(10)`,
  which runs a little slower than 100 Hz because reading and printing also take time.
  This sketch reads the ADXL345's built-in queue (FIFO) instead, so samples are exactly
  evenly spaced, and the counter shows when any are missing.
- **Hourly files, raw counts.** Each file holds the Pi's UTC receive time, a sample
  counter, and x/y/z counts. Raw counts are exact. `read_logs.py` converts them to g, to
  smoothed UTC times and to Julian Date.
- **Storage.** About 2.6 MB per hour compressed, roughly 60 MB a day or 2 GB a month. A
  32 GB SD card holds more than a year of data.

## 1. Wire the sensor

| ADXL345 pin | Arduino Uno | ESP32 (as in your MEMS usage notes) |
|---|---|---|
| VCC (or 3V3) | 3.3V | 3V3 (not 5V) |
| GND | GND | GND |
| SDA | A4 | D21 |
| SCL | A5 | D22 |
| CS | 3.3V | 3V3 |
| SDO | GND | GND |

CS → 3.3V puts the sensor in I2C mode. SDO → GND sets its address to 0x53. Many ADXL345
boards already connect these two pins for you, which is why your ESP32 wiring worked with
only four wires. Your notes from July mention connection problems. Loose jumper wires are the usual cause, so solder
the header pins if you can and tape the wires down. Fix the sensor board firmly to the
floor (screw it to a small block, or use hot glue). A board that hangs on its wires
records the wires wobbling instead of the ground moving.

## 2. Flash the board (from your computer)

1. Open `quakelog_adxl345.ino` in the Arduino IDE. It uses only the built-in `Wire`
   library, so the Adafruit library isn't needed. On the Uno, if the IDE says
   `setWireTimeout` is missing, update the "Arduino AVR Boards" core in Boards Manager.
2. Select **Arduino Uno** or **ESP32 Dev Module**, choose the port, then click Upload.
3. Open **Serial Monitor** at **115200** baud. You should see:
   ```
   #QUAKELOG v1 sensor=ADXL345 rate_hz=100 range_g=16 full_res=1 scale_g_per_count=0.0039
   0,-2,4,257
   1,-3,3,255
   ...
   ```
   With the board lying flat, z should be about **256** (1 g of gravity) and x and y
   close to 0. Tapping the table should make the numbers jump.
   If you get `#ERROR ADXL345 not found`, the wiring is the problem. Check SDA, SCL, CS and SDO.
4. Close Serial Monitor before moving on. Only one program can use the port at a time.

## 3. Set up the Raspberry Pi

You need Raspberry Pi OS (any recent version) with Wi-Fi or Ethernet working, because
the Pi gets the correct time from the internet.

1. Copy the `pi` folder onto the Pi (USB stick, or `scp -r pi <user>@<pi-address>:~/`).
2. Plug the Uno or ESP32 into one of the Pi's USB ports.
3. Run a quick manual test first:
   ```bash
   sudo apt install -y python3-serial
   python3 ~/pi/quakelog.py --station TEST --data-dir ~/quake_test
   ```
   You should see `serial opened /dev/...` and then `writing .../TEST_...csv`. Leave it
   running for about 70 seconds and a line like this appears:
   ```
   rate=100.0 Hz rows=6000 gaps=0 lost_samples=0 bad_lines=0 file=...
   ```
   To watch it live while it runs, open a second terminal and run
   `python3 ~/pi/quakewatch.py --data-dir ~/quake_test`. Press Ctrl+C to stop both.
4. Install it as a service that starts on boot. Give each Pi its own station name:
   ```bash
   cd ~/pi
   sudo ./install.sh STA01
   ```

## 4. Check that it's working (live)

Run `quakewatch` on the Pi. It refreshes every second and doesn't interrupt the logger:

```
quakewatch  2026-10-08 05:52:58 UTC   status: OK - collecting

service    active
file       2026-10-08/STA01_20261008T055246Z.csv
disk free  28.4 GB  (about 437 days of data left)
last data  0.2 s ago    rate 100.0 Hz    missing 0 in last 10 s
latest     x +0.004 g   y -0.004 g   z +0.994 g
noise      x 5.6 mg   y 5.5 mg   z 5.5 mg   (std over 10 s)
vibration  |▃▃▃▃▃▃▃▃▃▃▃▃▃█▅▃▃▃▃▃|  last 10 s, top of scale = 240 mg

recent events (events.log):
  ...
```

- **status** is `OK - collecting`, `WARNING` (missing samples, low rate, low disk, or a
  reading far from 1 g) or `NOT LOGGING` (no new data for 5 s, or the service is
  stopped). Any problem is listed under it in plain words.
- **vibration** is a 10-second bar graph. Stomp near the sensor and you should see a tall
  bar appear at the right within a second. That's your quick control test.
- From your computer, `ssh -t <user>@<pi-address> quakewatch` shows the same screen remotely.
- `quakewatch --once` prints one report and exits (exit code 0 = OK, 1 = warning,
  2 = not logging), which is handy for a quick check or a script.

Other checks if you want more detail:

```bash
systemctl status quakelog                 # should say "active (running)"
journalctl -u quakelog -f                 # live log; a rate line every minute, should be ~100.0 Hz
cat ~/quake_data/events.log               # restarts, disconnects, dropped samples
ls -lh ~/quake_data/$(date -u +%F)/       # today's files; finished hours end in .csv.gz
tail -3 ~/quake_data/$(date -u +%F)/*.csv # newest samples in the current hour's file
```

Things to try once, so you can trust it when it's left alone:
- **Unplug the USB cable** for 10 s and plug it back in. `events.log` should show
  `no Arduino found`, then `serial opened`, and logging carries on.
- **Reboot the Pi** (`sudo reboot`). Logging should start again by itself.
- **Jump next to the sensor** and write down the time. The x/y/z values should spike
  then (step 6 shows how to plot it). Your notes asked for this calibration check.

## 5. Copy the data to your computer

Pick whichever is easier:
- **Over the network** (from your computer's terminal):
  `scp -r <user>@<pi-address>:~/quake_data ./quake_data`
  Or use `rsync -av` instead of `scp -r`, so it only copies new files each time.
- **USB stick:** plug it into the Pi and copy `~/quake_data` onto it.

The logger keeps running while you copy. The file for the current hour is still plain
`.csv` and is still being written.

## 6. Open it for analysis / ML

```bash
pip install pandas numpy matplotlib
python computer/read_logs.py quake_data          # summary: samples, gaps, rate, noise level
python computer/read_logs.py quake_data --plot   # plot the last 10 minutes
```

In Python or Jupyter:

```python
from read_logs import load, to_windows
df = load("quake_data")        # columns: time_utc, jd (Julian Date), x_g.., x_ms2.., segment, ...
X, starts = to_windows(df)     # shape (n_windows, 6000, 3), like STEAD's 60 s x 3-channel traces
```

`to_windows` matches the shape of STEAD traces. The `x_ms2`, `y_ms2`, `z_ms2` columns are in m/s², the same units as your earlier
Adafruit-library recordings, so your Colab processing can use them. Mount the sensor with x pointing East,
y North and z up so the channels line up with STEAD's E, N, Z. One difference: STEAD is
mostly seismometer velocity data, and the ADXL345 measures acceleration. Compare features
(frequency content, peaks relative to background noise) rather than raw amplitudes when
you combine the two.

## Troubleshooting

| What you see | Likely cause / fix |
|---|---|
| `#ERROR ADXL345 not found` | Wiring. Check SDA and SCL (Uno: A4/A5, ESP32: D21/D22), 3.3V power, and that GND is shared |
| `no Arduino found on USB, waiting` | Cable not plugged in, or it's a charge-only cable. Try another one |
| `Permission denied: /dev/ttyACM0` (manual test) | Run `sudo usermod -aG dialout $USER`, then log out and back in |
| rate well below 100 Hz, or many `gap:` lines | Loose sensor wires or a weak power supply. Use the official Pi power supply |
| `#WARN fifo_overflow` | The board fell behind. This should not happen at 100 Hz. Tell me if it does |
| `Pi clock not NTP-synced` | The Pi has no internet, so timestamps may be wrong. Connect Wi-Fi, or add a DS3231 clock module (~$3) for sites without internet |
| Values stuck at the same number | Sensor lost power or I2C. The sketch re-initialises it automatically; check the wires |

## Power and safety

Power the Pi from its official USB-C supply (5 V 3 A for a Pi 4, 5 V 5 A for a Pi 5).
The Uno or ESP32 and the sensor draw well under 0.5 A through the USB cable, so nothing else needs power
and there's no battery to rewire. Put the Pi where air can flow around it, not in a
sealed box in the sun.
