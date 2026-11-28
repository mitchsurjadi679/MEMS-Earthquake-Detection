#!/usr/bin/env bash
# install.sh - set up quakelog as a service that starts on boot and restarts if it crashes.
# Run on the Raspberry Pi from this folder:   sudo ./install.sh STA01
# (STA01 = a short name for this sensor; use a different one for each Pi)
set -euo pipefail

STATION="${1:-STA01}"
RUN_USER="${SUDO_USER:-$(whoami)}"
RUN_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
DATA_DIR="$RUN_HOME/quake_data"

if [ "$(id -u)" -ne 0 ]; then
  echo "Please run with sudo:  sudo ./install.sh $STATION" >&2
  exit 1
fi

echo "Installing pyserial..."
apt-get update -qq
apt-get install -y -qq python3-serial

echo "Copying logger to /opt/quakelog..."
install -d /opt/quakelog
install -m 755 "$(dirname "$0")/quakelog.py" /opt/quakelog/quakelog.py
install -m 755 "$(dirname "$0")/quakewatch.py" /opt/quakelog/quakewatch.py

# 'quakewatch' command: live status screen for this station's data.
cat > /usr/local/bin/quakewatch <<CMD
#!/bin/sh
exec /usr/bin/python3 /opt/quakelog/quakewatch.py --data-dir "$DATA_DIR" "\$@"
CMD
chmod 755 /usr/local/bin/quakewatch

# Lets the logger open the Arduino's serial port without root.
usermod -aG dialout "$RUN_USER"

install -d -o "$RUN_USER" -g "$RUN_USER" "$DATA_DIR"

cat > /etc/systemd/system/quakelog.service <<UNIT
[Unit]
Description=ADXL345 vibration logger (Arduino over USB serial)
After=time-sync.target
Wants=time-sync.target

[Service]
User=$RUN_USER
Group=dialout
ExecStart=/usr/bin/python3 /opt/quakelog/quakelog.py --station $STATION --data-dir $DATA_DIR
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable --now quakelog.service

echo
echo "Done. Station $STATION is logging to $DATA_DIR"
echo "Live status:     quakewatch        (or: quakewatch --once)"
echo "Service state:   systemctl status quakelog"
echo "Live log:        journalctl -u quakelog -f"
