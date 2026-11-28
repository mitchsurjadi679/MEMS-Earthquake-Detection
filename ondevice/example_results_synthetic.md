# On-node detector results

Data: synthetic quakes, synthetic noise. Quakes train/val/test 240/80/80; noise hours 6.0/2.0/2.0. Threshold target 1 false alarms per day on validation noise (floor 0.5). Seed 0.

> Synthetic stand-in data. These numbers only show the code works end to end.

Modes: **trigger** = STA/LTA starts a window and the model confirms it (two-stage); **scan** = the model checks a window every 0.5 s with no trigger.

Detected = share of test quakes where a window that sees the P-wave, starting no later than 3 s after it, passes the threshold. Delay = seconds from the P-wave reaching the sensor to the decision. False alarms are counted on test noise recordings only, at most one per 5 s.

## One sensor

| mode | window s | threshold | detected | false alarms/h | false alarms/day | delay median s | delay p90 s |
|---|---|---|---|---|---|---|---|
| trigger | 0.5 | 0.999 | 0.24 | 0.00 | 0.0 | 0.57 | 1.35 |
| trigger | 1 | 0.850 | 0.88 | 0.00 | 0.0 | 1.10 | 1.93 |
| trigger | 2 | 0.500 | 0.90 | 0.00 | 0.0 | 2.09 | 2.92 |
| trigger | 3 | 0.500 | 0.88 | 0.00 | 0.0 | 3.09 | 3.89 |
| scan | 0.5 | 0.999 | 0.75 | 0.00 | 0.0 | 1.24 | 2.54 |
| scan | 1 | 0.999 | 0.76 | 0.00 | 0.0 | 0.99 | 2.49 |
| scan | 2 | 0.975 | 0.97 | 1.50 | 36.0 | 0.49 | 1.49 |
| scan | 3 | 0.999 | 0.93 | 0.00 | 0.0 | 1.49 | 2.99 |

## Detected by SNR (one sensor)

| mode | window s | SNR < 0 dB | 0-5 dB | 5-10 dB | >= 10 dB |
|---|---|---|---|---|---|
| trigger | 0.5 | 0.00 | 0.36 | 0.20 | 0.29 |
| trigger | 1 | 0.42 | 1.00 | 0.85 | 1.00 |
| trigger | 2 | 0.50 | 1.00 | 0.90 | 1.00 |
| trigger | 3 | 0.50 | 0.93 | 0.85 | 1.00 |
| scan | 0.5 | 0.08 | 0.71 | 0.80 | 0.97 |
| scan | 1 | 0.17 | 0.64 | 0.85 | 0.97 |
| scan | 2 | 0.83 | 1.00 | 1.00 | 1.00 |
| scan | 3 | 0.67 | 0.93 | 0.95 | 1.00 |

## Stage 1 alone (STA/LTA, no model) vs both stages, trigger mode

| window s | STA/LTA detected | STA/LTA false alarms/h | with model detected | with model false alarms/h |
|---|---|---|---|---|
| 0.5 | 0.91 | 35.50 | 0.24 | 0.00 |
| 1 | 0.91 | 35.00 | 0.88 | 0.00 |
| 2 | 0.91 | 34.50 | 0.90 | 0.00 |
| 3 | 0.91 | 34.50 | 0.88 | 0.00 |

## 2-of-3 sensor voting

Each test quake is played on 3 sensors with different noise. Noise-only false alarms use 3 different noise recordings side by side, so a disturbance never reaches more than one sensor. In a real building a truck or a slammed door can shake all 3, so measure this on real recordings from all 3 sensors before trusting it.

| mode | window s | detected | false alarms/h | delay median s |
|---|---|---|---|---|
| trigger | 0.5 | 0.15 | 0.00 | 0.56 |
| trigger | 1 | 0.89 | 0.00 | 1.09 |
| trigger | 2 | 0.85 | 0.00 | 2.09 |
| trigger | 3 | 0.84 | 0.00 | 3.09 |
| scan | 0.5 | 0.69 | 0.00 | 0.99 |
| scan | 1 | 0.75 | 0.00 | 0.99 |
| scan | 2 | 0.97 | 0.00 | 0.49 |
| scan | 3 | 0.88 | 0.00 | 1.49 |
