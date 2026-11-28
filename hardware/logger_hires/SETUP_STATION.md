# Setting up a station (with Google Drive copy)

Written for station 1 (`quakepi1`, `URBAN_1`). For station 2 or 3, swap in `quakepi2` / `URBAN_2` or `quakepi3` / `URBAN_3`.

The Arduino keeps its sketch, so it doesn't need reflashing.

## 1. Flash the card (Mac, Raspberry Pi Imager)

Use the same settings as last time:

- Hostname: `quakepi1`
- User: `mitchelsurjadi`, with your password
- Wi-Fi: `casademimi` and its password
- SSH: on, with password authentication

Let it run until it says **finished**. Don't stop it partway.

## 2. Connect Google Drive (Mac, one time only)

You only do this once. Stations 2 and 3 reuse the same file.

```
brew install rclone
rclone config create gdrive drive scope=drive
```

A browser window opens. Sign in with the Google account that has your `EARTHQUAKE LOGGER` folder and click Allow. Then copy the login file into your pi folder:

```
cp "$(rclone config file | tail -1)" "/Users/mitchel/Desktop/EARTHQUAKE LOGGER/pi/"
```

Also put `extras.sh` (attached in the chat) into that same `pi` folder. It should then hold `install.sh`, `quakelog.py`, `quakewatch.py`, `extras.sh` and `rclone.conf`.

## 3. Install on the Pi

Put the card in the Pi, plug it in, and wait about 2 minutes. Then on the Mac:

```
ssh-keygen -R quakepi1.local
scp -r "/Users/mitchel/Desktop/EARTHQUAKE LOGGER/pi" mitchelsurjadi@quakepi1.local:~
ssh mitchelsurjadi@quakepi1.local
```

Now you're on the Pi:

```
cd ~/pi && sudo bash install.sh URBAN_1 && sudo bash extras.sh URBAN_1
```

The last lines should say **Google Drive copy works.** Recording has started.

## 4. Pi Connect (still on the Pi)

```
sudo apt install -y rpi-connect-lite && rpi-connect on && loginctl enable-linger && rpi-connect signin
```

## 5. Check it

```
quakewatch --once
```

## Seeing the data on your laptop

Every 5 minutes the Pi updates Google Drive, in `My Drive / EARTHQUAKE LOGGER / quake_data / URBAN_1 /`:

- `live/URBAN_1_last10min.csv`: the last 10 minutes of readings, refreshed every 5 minutes. Open it on drive.google.com to see that it's recording. The newest rows should be from the last 5 minutes.
- `<date>/URBAN_1_<time>Z.csv.gz`: one file per finished hour. These are your actual dataset.

Load them in Colab:

```
df = load('/content/drive/MyDrive/EARTHQUAKE LOGGER/quake_data/URBAN_1/2026-10-30', flip_upside_down=True)
live = load('/content/drive/MyDrive/EARTHQUAKE LOGGER/quake_data/URBAN_1/live', flip_upside_down=True)
```

When you load the whole `URBAN_1` folder, the loader skips `live/`, so no rows get counted twice. For updated data right now, run `quakesync` on the Pi. For a truly live view, open the Pi Connect remote shell and run `tail -f "$(ls -t ~/quake_data/*/*.csv | head -1)"`.

## What extras.sh adds

- **Hires scale:** sets the scale to 0.00024375 g, so you no longer need the separate `sed` line.
- **Freeze watchdog:** if the Pi freezes, it reboots itself within 15 seconds, and logging resumes.
- **Wi-Fi:** turns off Wi-Fi power saving.
- **Crash logs:** system logs survive a reboot. After an outage, `journalctl -b -1 | tail -50` shows what happened just before it.
- **Drive copy:** the Google Drive copy every 5 minutes (finished hours plus the live snapshot), plus the `quakesync` command to copy now.

The Pi stores a Google login (`rclone.conf`) that can read and write your Drive, so keep the card at the station.
