#!/usr/bin/env bash
# extras.sh - run once after install.sh on each station:   sudo bash extras.sh URBAN_1
#  - sets the hires scale (16 summed readings per line)
#  - auto-reboots the Pi if it ever freezes (hardware watchdog)
#  - turns off Wi-Fi power saving, keeps system logs across reboots
#  - if rclone.conf is next to this script: copies finished hours and a last-10-minutes snapshot to Google Drive every 5 minutes
set -euo pipefail

STATION="${1:?usage: sudo bash extras.sh URBAN_1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN_USER="${SUDO_USER:-$(whoami)}"
RUN_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
DATA_DIR="$RUN_HOME/quake_data"
DRIVE_DIR="gdrive:EARTHQUAKE LOGGER/quake_data/$STATION"

if [ "$(id -u)" -ne 0 ]; then
  echo "Please run with sudo:  sudo bash extras.sh $STATION" >&2
  exit 1
fi

echo "Setting hires scale..."
sed -i 's/^SCALE_G_PER_COUNT = .*/SCALE_G_PER_COUNT = 0.00024375/' /opt/quakelog/quakelog.py
systemctl restart quakelog  # rewrites station.json with the new scale

echo "Turning on the freeze watchdog..."
install -d /etc/systemd/system.conf.d
printf '[Manager]\nRuntimeWatchdogSec=15s\n' > /etc/systemd/system.conf.d/watchdog.conf
systemctl daemon-reexec

echo "Turning off Wi-Fi power saving..."
install -d /etc/NetworkManager/conf.d
printf '[connection]\nwifi.powersave = 2\n' > /etc/NetworkManager/conf.d/wifi-powersave-off.conf
systemctl reload NetworkManager || true

echo "Keeping system logs across reboots..."
install -d /var/log/journal
systemctl restart systemd-journald

if [ -f "$HERE/rclone.conf" ]; then
  echo "Setting up Google Drive copy every 5 minutes..."
  apt-get install -y -qq rclone
  install -d -o "$RUN_USER" -g "$RUN_USER" "$RUN_HOME/.config/rclone"
  install -m 600 -o "$RUN_USER" -g "$RUN_USER" "$HERE/rclone.conf" "$RUN_HOME/.config/rclone/rclone.conf"

  # 'quakesync' command: copy finished hours, then refresh a snapshot of the
  # last 10 minutes (60000 rows at 100/s) as live/<station>_last10min.csv.
  cat > /usr/local/bin/quakesync <<CMD
#!/bin/sh
rclone copy "$DATA_DIR" "$DRIVE_DIR" --exclude "*.csv" "\$@" || exit 1
latest=\$(ls -t "$DATA_DIR"/*/*.csv 2>/dev/null | head -1)
[ -n "\$latest" ] || exit 0
snap="$RUN_HOME/.quake_live.csv"
{ head -n 1 "\$latest"; tail -n +2 "\$latest" | tail -n 60000; } > "\$snap"
exec rclone copyto "\$snap" "$DRIVE_DIR/live/${STATION}_last10min.csv"
CMD
  chmod 755 /usr/local/bin/quakesync

  cat > /etc/systemd/system/quakesync.service <<UNIT
[Unit]
Description=Copy finished quake data hours to Google Drive
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
User=$RUN_USER
ExecStart=/usr/local/bin/quakesync
UNIT

  cat > /etc/systemd/system/quakesync.timer <<UNIT
[Unit]
Description=Google Drive copy of quake data every 5 minutes

[Timer]
OnCalendar=*:0/5
Persistent=true

[Install]
WantedBy=timers.target
UNIT

  systemctl daemon-reload
  systemctl enable --now quakesync.timer
  echo "Test copy to Google Drive..."
  sudo -u "$RUN_USER" /usr/local/bin/quakesync && echo "Google Drive copy works." || echo "Google Drive copy FAILED, check rclone.conf"
else
  echo "No rclone.conf next to this script, skipping the Google Drive copy."
fi

echo
echo "Done. Every 5 min, Google Drive gets finished hours and live/${STATION}_last10min.csv"
echo "in EARTHQUAKE LOGGER/quake_data/$STATION"
echo "Copy now:             quakesync"
echo "Last copy:            systemctl status quakesync"
echo "Logs before a crash:  journalctl -b -1 | tail -50"
