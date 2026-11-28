# Experiment results

> **Synthetic stand-in data** (at least partly). These numbers only show the bench runs end to end. They say nothing about real quakes or your sensor.

Data: STEAD stand-in (synthetic), own-sensor stand-in (synthetic). 120 quake traces, 80 STEAD noise traces, 0.7 h of own-sensor noise. 30% of earthquakes, noise stations and logger chunks held out; 2 seeds (mean ± std).

Baseline: input=features, feature_set=e3ws, window_s=10, placement=after_p, band=1-7, taper=both, normalize=channel, augment=none, noise_source=both, neg_ratio=3, balance=weighted, model=xgb, hard_negatives=0, alarm=3@0.8, split=event

Columns: MCC and PR-AUC are window scores on the held-out streams (quake windows = 0.5-4.5 s after P). 'win recall' is the share of those quake windows scored >= 0.5. 'detected' = an alarm starts within 10.5 s after P under the alarm rule. 'your noise' quakes are held-out STEAD quakes buried in held-out own-sensor noise at -5 to 20 dB. False alarms/h count alarm starts on noise streams.

## input

_E3WS-style features vs Kaelynn Rose-style spectrogram / envelope inputs_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| features (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| spectrogram | 0.607 ± 0.050 | 0.717 ± 0.038 | 0.80 ± 0.00 | 0.42 ± 0.04 | 0.89 ± 0.00 | 0.50 ± 0.00 | 3.2 ± 0.4 | 3.1 ± 4.4 | 0.0 ± 0.0 | 1.9 ± 0.0 |
| envelope | 0.475 ± 0.026 | 0.657 ± 0.028 | 0.70 ± 0.00 | 0.45 ± 0.05 | 0.72 ± 0.00 | 0.43 ± 0.02 | 3.5 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.4 ± 0.0 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| features | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| spectrogram | 0.75 | 1.00 | 1.00 | 1.00 | 0.86 | 0.96 | 1.00 | 0.07 | 0.31 | 0.69 | 0.79 |
| envelope | 0.41 | 0.96 | 1.00 | 1.00 | 0.66 | 0.89 | 1.00 | 0.07 | 0.25 | 0.54 | 0.71 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| features | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| spectrogram | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 |
| envelope | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## feature_set

_drop or keep one feature group at a time (E3WS has all of them)_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| e3ws (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| e3ws+stalta | 0.535 ± 0.077 | 0.700 ± 0.046 | 0.76 ± 0.02 | 0.49 ± 0.06 | 0.88 ± 0.06 | 0.57 ± 0.06 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.9 ± 0.5 | 0.4 ± 0.0 |
| unitfree | 0.513 ± 0.080 | 0.685 ± 0.051 | 0.77 ± 0.00 | 0.47 ± 0.08 | 0.86 ± 0.04 | 0.56 ± 0.04 | 3.5 ± 0.0 | 0.0 ± 0.0 | 13.8 ± 4.5 | 0.4 ± 0.0 |
| -pol | 0.484 ± 0.090 | 0.673 ± 0.044 | 0.76 ± 0.01 | 0.41 ± 0.05 | 0.88 ± 0.06 | 0.49 ± 0.02 | 3.5 ± 0.0 | 3.1 ± 4.4 | 13.8 ± 4.5 | 0.4 ± 0.0 |
| -energy | 0.479 ± 0.103 | 0.659 ± 0.038 | 0.75 ± 0.00 | 0.42 ± 0.04 | 0.86 ± 0.00 | 0.53 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 8.1 ± 3.5 | 0.4 ± 0.0 |
| -envelope | 0.509 ± 0.084 | 0.686 ± 0.054 | 0.77 ± 0.01 | 0.47 ± 0.09 | 0.88 ± 0.02 | 0.53 ± 0.04 | 3.5 ± 0.0 | 0.0 ± 0.0 | 14.1 ± 0.0 | 0.4 ± 0.0 |
| -zcr | 0.522 ± 0.046 | 0.690 ± 0.039 | 0.75 ± 0.00 | 0.47 ± 0.05 | 0.86 ± 0.00 | 0.58 ± 0.04 | 3.5 ± 0.0 | 0.0 ± 0.0 | 8.5 ± 8.0 | 0.4 ± 0.0 |
| -psd | 0.530 ± 0.051 | 0.696 ± 0.039 | 0.77 ± 0.00 | 0.47 ± 0.06 | 0.88 ± 0.06 | 0.60 ± 0.02 | 3.5 ± 0.0 | 0.0 ± 0.0 | 4.9 ± 3.0 | 0.3 ± 0.0 |
| -mfcc | 0.510 ± 0.079 | 0.690 ± 0.043 | 0.77 ± 0.02 | 0.47 ± 0.07 | 0.88 ± 0.06 | 0.53 ± 0.08 | 3.5 ± 0.0 | 0.0 ± 0.0 | 15.2 ± 6.5 | 0.3 ± 0.0 |
| pol | 0.350 ± 0.041 | 0.588 ± 0.033 | 0.73 ± 0.02 | 0.47 ± 0.05 | 0.79 ± 0.02 | 0.62 ± 0.02 | 3.5 ± 0.0 | 0.0 ± 0.0 | 26.5 ± 17.5 | 0.1 ± 0.0 |
| energy | 0.534 ± 0.011 | 0.695 ± 0.019 | 0.76 ± 0.01 | 0.50 ± 0.06 | 0.85 ± 0.02 | 0.58 ± 0.04 | 3.2 ± 0.4 | 12.4 ± 8.7 | 3.2 ± 0.5 | 0.2 ± 0.1 |
| envelope | 0.485 ± 0.013 | 0.678 ± 0.005 | 0.77 ± 0.00 | 0.49 ± 0.00 | 0.89 ± 0.00 | 0.60 ± 0.06 | 3.5 ± 0.0 | 9.3 ± 4.4 | 3.2 ± 0.5 | 0.1 ± 0.0 |
| psd | 0.304 ± 0.048 | 0.541 ± 0.024 | 0.69 ± 0.05 | 0.35 ± 0.00 | 0.76 ± 0.02 | 0.40 ± 0.10 | 3.5 ± 0.0 | 0.0 ± 0.0 | 29.6 ± 22.0 | 0.1 ± 0.0 |
| mfcc | 0.299 ± 0.060 | 0.535 ± 0.006 | 0.70 ± 0.07 | 0.36 ± 0.06 | 0.83 ± 0.16 | 0.46 ± 0.06 | 3.5 ± 0.0 | 0.0 ± 0.0 | 6.4 ± 1.0 | 0.2 ± 0.0 |
| stalta | 0.507 ± 0.064 | 0.722 ± 0.005 | 0.77 ± 0.04 | 0.62 ± 0.02 | 0.90 ± 0.02 | 0.75 ± 0.04 | 3.5 ± 0.0 | 9.3 ± 4.4 | 12.4 ± 2.5 | 0.1 ± 0.0 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e3ws | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| e3ws+stalta | 0.72 | 1.00 | 1.00 | 1.00 | 0.88 | 0.89 | 1.00 | 0.07 | 0.50 | 0.77 | 0.82 |
| unitfree | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.50 | 0.77 | 0.79 |
| -pol | 0.72 | 1.00 | 1.00 | 1.00 | 0.88 | 0.89 | 1.00 | 0.07 | 0.31 | 0.69 | 0.74 |
| -energy | 0.69 | 1.00 | 1.00 | 1.00 | 0.84 | 0.93 | 1.00 | 0.07 | 0.38 | 0.77 | 0.79 |
| -envelope | 0.72 | 1.00 | 1.00 | 1.00 | 0.86 | 0.93 | 1.00 | 0.07 | 0.44 | 0.69 | 0.79 |
| -zcr | 0.69 | 1.00 | 1.00 | 1.00 | 0.84 | 0.93 | 1.00 | 0.07 | 0.50 | 0.92 | 0.79 |
| -psd | 0.72 | 1.00 | 1.00 | 1.00 | 0.88 | 0.89 | 1.00 | 0.11 | 0.44 | 0.85 | 0.86 |
| -mfcc | 0.72 | 1.00 | 1.00 | 1.00 | 0.88 | 0.89 | 1.00 | 0.07 | 0.50 | 0.69 | 0.74 |
| pol | 0.56 | 0.96 | 1.00 | 1.00 | 0.81 | 0.82 | 1.00 | 0.26 | 0.56 | 0.77 | 0.79 |
| energy | 0.66 | 1.00 | 1.00 | 1.00 | 0.84 | 0.89 | 1.00 | 0.11 | 0.50 | 0.83 | 0.79 |
| envelope | 0.75 | 1.00 | 1.00 | 1.00 | 0.88 | 0.93 | 1.00 | 0.15 | 0.50 | 0.83 | 0.86 |
| psd | 0.50 | 0.96 | 1.00 | 1.00 | 0.72 | 0.89 | 1.00 | 0.07 | 0.25 | 0.56 | 0.64 |
| mfcc | 0.75 | 0.85 | 1.00 | 1.00 | 0.78 | 0.93 | 1.00 | 0.07 | 0.31 | 0.69 | 0.68 |
| stalta | 0.78 | 1.00 | 1.00 | 1.00 | 0.92 | 0.89 | 1.00 | 0.45 | 0.69 | 0.83 | 0.89 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| e3ws | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| e3ws+stalta | 10.94 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| unitfree | 13.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| -pol | 13.76 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 |
| -energy | 8.12 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| -envelope | 14.12 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| -zcr | 8.47 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| -psd | 4.94 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| -mfcc | 15.18 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| pol | 26.47 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| energy | 3.18 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 |
| envelope | 3.18 | 0.00 | 0.00 | 116.67 | 0.00 | 0.00 | 0.00 |
| psd | 29.65 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| mfcc | 6.35 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| stalta | 12.35 | 0.00 | 0.00 | 66.67 | 25.00 | 0.00 | 0.00 |

## window_s

_TFEQ/Ravishan use 2 s, E3WS 10 s_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.554 ± 0.077 | 0.699 ± 0.040 | 0.76 ± 0.01 | 0.54 ± 0.04 | 0.81 ± 0.00 | 0.57 ± 0.06 | 3.0 ± 0.7 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.4 ± 0.1 |
| 4 | 0.578 ± 0.102 | 0.731 ± 0.058 | 0.82 ± 0.00 | 0.54 ± 0.06 | 0.83 ± 0.04 | 0.58 ± 0.04 | 2.5 ± 0.0 | 0.0 ± 0.0 | 4.1 ± 1.3 | 0.5 ± 0.0 |
| 10 (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.59 | 0.96 | 1.00 | 1.00 | 0.83 | 0.82 | 1.00 | 0.11 | 0.50 | 0.75 | 0.79 |
| 4 | 0.66 | 0.96 | 1.00 | 1.00 | 0.87 | 0.82 | 1.00 | 0.11 | 0.50 | 0.83 | 0.79 |
| 10 | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 4 | 4.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 10 | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## placement

_E3WS: end 0.5-4 s after P; LEQNet: P anywhere; TFEQ/Ravishan: start at P_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| after_p (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| p_anywhere | 0.638 ± 0.032 | 0.720 ± 0.034 | 0.76 ± 0.01 | 0.46 ± 0.03 | 0.92 ± 0.00 | 0.68 ± 0.02 | 3.5 ± 0.0 | 0.0 ± 0.0 | 3.2 ± 0.5 | 0.5 ± 0.0 |
| p_start | 0.507 ± 0.030 | 0.573 ± 0.003 | 0.39 ± 0.06 | 0.25 ± 0.02 | 0.86 ± 0.04 | 0.69 ± 0.04 | 5.5 ± 0.0 | 0.0 ± 0.0 | 1.8 ± 2.5 | 0.4 ± 0.0 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| after_p | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| p_anywhere | 0.81 | 1.00 | 1.00 | 1.00 | 0.92 | 0.93 | 1.00 | 0.38 | 0.62 | 0.83 | 0.82 |
| p_start | 0.72 | 0.96 | 1.00 | 1.00 | 0.91 | 0.82 | 1.00 | 0.38 | 0.69 | 0.83 | 0.82 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| after_p | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p_anywhere | 3.18 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p_start | 1.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## band

_E3WS detects in 1-7 Hz_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-7 (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| 1-20 | 0.655 ± 0.020 | 0.731 ± 0.047 | 0.86 ± 0.03 | 0.39 ± 0.06 | 0.90 ± 0.06 | 0.50 ± 0.04 | 2.5 ± 0.0 | 3.1 ± 4.4 | 8.5 ± 8.0 | 0.4 ± 0.1 |
| 2-15 | 0.774 ± 0.045 | 0.793 ± 0.048 | 0.91 ± 0.05 | 0.52 ± 0.13 | 0.94 ± 0.08 | 0.57 ± 0.10 | 2.5 ± 0.0 | 0.0 ± 0.0 | 6.4 ± 1.0 | 0.4 ± 0.0 |
| 0.5-45 | 0.537 ± 0.000 | 0.610 ± 0.025 | 0.78 ± 0.01 | 0.23 ± 0.02 | 0.85 ± 0.02 | 0.29 ± 0.02 | 3.0 ± 0.7 | 0.0 ± 0.0 | 8.1 ± 3.5 | 0.5 ± 0.1 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1-7 | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| 1-20 | 0.81 | 0.96 | 1.00 | 1.00 | 0.89 | 0.96 | 1.00 | 0.04 | 0.31 | 0.69 | 0.82 |
| 2-15 | 0.88 | 1.00 | 1.00 | 1.00 | 0.93 | 1.00 | 1.00 | 0.07 | 0.31 | 0.75 | 0.93 |
| 0.5-45 | 0.66 | 1.00 | 1.00 | 1.00 | 0.84 | 0.89 | 1.00 | 0.00 | 0.00 | 0.15 | 0.74 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| 1-7 | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1-20 | 8.47 | 0.00 | 0.00 | 16.67 | 0.00 | 0.00 | 0.00 |
| 2-15 | 6.35 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.5-45 | 8.12 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## taper

_E3WS tapers both ends, which also dims the newest samples where the P onset is_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| both (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| start | 0.605 ± 0.060 | 0.733 ± 0.038 | 0.84 ± 0.01 | 0.45 ± 0.06 | 0.86 ± 0.04 | 0.44 ± 0.08 | 2.5 ± 0.0 | 0.0 ± 0.0 | 7.8 ± 1.0 | 0.5 ± 0.1 |
| none | 0.600 ± 0.037 | 0.724 ± 0.035 | 0.84 ± 0.05 | 0.44 ± 0.06 | 0.82 ± 0.02 | 0.46 ± 0.06 | 2.5 ± 0.0 | 0.0 ± 0.0 | 11.3 ± 4.0 | 0.4 ± 0.0 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| both | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| start | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.04 | 0.31 | 0.44 | 0.79 |
| none | 0.62 | 0.96 | 1.00 | 1.00 | 0.80 | 0.89 | 1.00 | 0.04 | 0.31 | 0.52 | 0.79 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| both | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| start | 7.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| none | 11.29 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## normalize

_LEQNet/EQTransformer divide each channel by its own std; 'shared' keeps axis ratios_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.313 ± 0.090 | 0.492 ± 0.020 | 0.79 ± 0.02 | 0.00 ± 0.00 | 0.92 ± 0.04 | 0.00 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 22.2 ± 16.5 | 0.4 ± 0.0 |
| channel (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| shared | 0.514 ± 0.064 | 0.676 ± 0.048 | 0.78 ± 0.00 | 0.42 ± 0.08 | 0.90 ± 0.02 | 0.53 ± 0.04 | 3.5 ± 0.0 | 0.0 ± 0.0 | 17.6 ± 5.0 | 0.5 ± 0.0 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.81 | 1.00 | 1.00 | 1.00 | 0.92 | 0.93 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| channel | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| shared | 0.78 | 1.00 | 1.00 | 1.00 | 0.90 | 0.93 | 1.00 | 0.04 | 0.31 | 0.83 | 0.82 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| none | 22.24 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| channel | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| shared | 17.65 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## augment

_LEQNet: dead channels and gaps; 'sensor_noise': bury STEAD quakes in your own noise_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| none (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| sensor_noise | 0.582 ± 0.054 | 0.782 ± 0.021 | 0.80 ± 0.01 | 0.65 ± 0.03 | 0.90 ± 0.02 | 0.72 ± 0.04 | 3.5 ± 0.0 | 3.1 ± 4.4 | 9.5 ± 1.5 | 0.7 ± 0.0 |
| drop_gap | 0.556 ± 0.051 | 0.685 ± 0.037 | 0.73 ± 0.02 | 0.41 ± 0.05 | 0.88 ± 0.06 | 0.56 ± 0.04 | 3.5 ± 0.0 | 0.0 ± 0.0 | 4.9 ± 3.0 | 0.7 ± 0.1 |
| both | 0.640 ± 0.015 | 0.781 ± 0.013 | 0.78 ± 0.00 | 0.62 ± 0.01 | 0.90 ± 0.02 | 0.68 ± 0.06 | 3.5 ± 0.0 | 3.1 ± 4.4 | 3.5 ± 5.0 | 0.7 ± 0.0 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| sensor_noise | 0.78 | 1.00 | 1.00 | 1.00 | 0.92 | 0.89 | 1.00 | 0.30 | 0.69 | 0.92 | 0.89 |
| drop_gap | 0.72 | 1.00 | 1.00 | 1.00 | 0.88 | 0.89 | 1.00 | 0.07 | 0.44 | 0.77 | 0.82 |
| both | 0.78 | 1.00 | 1.00 | 1.00 | 0.92 | 0.89 | 1.00 | 0.18 | 0.69 | 0.83 | 0.89 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| none | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| sensor_noise | 9.53 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 |
| drop_gap | 4.94 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| both | 3.53 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 |

## noise_source

_E3WS trains the noise class on the station's own noise_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| stead | 0.658 ± 0.015 | 0.751 ± 0.004 | 0.77 ± 0.01 | 0.60 ± 0.02 | 0.86 ± 0.00 | 0.72 ± 0.08 | 3.5 ± 0.0 | 12.4 ± 8.7 | 3.5 ± 5.0 | 0.5 ± 0.0 |
| own | 0.079 ± 0.064 | 0.191 ± 0.034 | 0.97 ± 0.00 | 0.54 ± 0.11 | 0.96 ± 0.02 | 0.60 ± 0.06 | 0.5 ± 0.0 | 0.0 ± 0.0 | 80.8 ± 10.5 | 0.3 ± 0.0 |
| both (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stead | 0.69 | 1.00 | 1.00 | 1.00 | 0.87 | 0.89 | 1.00 | 0.50 | 0.56 | 0.83 | 0.86 |
| own | 0.94 | 0.96 | 1.00 | 1.00 | 0.94 | 1.00 | 1.00 | 0.07 | 0.38 | 0.94 | 0.89 |
| both | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| stead | 3.53 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 |
| own | 80.82 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| both | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## neg_ratio

_how many noise windows per quake window the model sees_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.432 ± 0.099 | 0.678 ± 0.049 | 0.81 ± 0.01 | 0.49 ± 0.08 | 0.90 ± 0.02 | 0.60 ± 0.06 | 3.2 ± 0.4 | 3.1 ± 4.4 | 31.8 ± 15.0 | 0.5 ± 0.0 |
| 3 (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| 10 | 0.594 ± 0.062 | 0.709 ± 0.046 | 0.74 ± 0.01 | 0.46 ± 0.06 | 0.86 ± 0.04 | 0.57 ± 0.02 | 3.5 ± 0.0 | 0.0 ± 0.0 | 3.5 ± 5.0 | 0.6 ± 0.1 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.78 | 1.00 | 1.00 | 1.00 | 0.90 | 0.93 | 1.00 | 0.07 | 0.50 | 0.92 | 0.82 |
| 3 | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| 10 | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.50 | 0.85 | 0.79 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| 1 | 31.76 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 |
| 3 | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 10 | 3.53 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## balance

_LEQNet uses class weights 0.11/0.89; E3WS trains unbalanced_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.603 ± 0.052 | 0.691 ± 0.043 | 0.73 ± 0.03 | 0.42 ± 0.06 | 0.85 ± 0.02 | 0.50 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 4.9 ± 3.0 | 0.5 ± 0.0 |
| weighted (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| undersample | 0.414 ± 0.105 | 0.665 ± 0.059 | 0.81 ± 0.00 | 0.49 ± 0.09 | 0.88 ± 0.02 | 0.58 ± 0.04 | 3.0 ± 0.7 | 0.0 ± 0.0 | 36.0 ± 21.0 | 0.4 ± 0.0 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.66 | 1.00 | 1.00 | 1.00 | 0.84 | 0.89 | 1.00 | 0.07 | 0.31 | 0.77 | 0.74 |
| weighted | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| undersample | 0.72 | 1.00 | 1.00 | 1.00 | 0.86 | 0.93 | 1.00 | 0.07 | 0.50 | 0.85 | 0.82 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| none | 4.94 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| weighted | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| undersample | 36.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## model

_E3WS: XGBoost; Rehman: XGBoost/RF/SVM/kNN/ANN; 'stalta' is the classic trigger_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| xgb (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| rf | 0.581 ± 0.053 | 0.701 ± 0.039 | 0.75 ± 0.00 | 0.45 ± 0.01 | 0.78 ± 0.04 | 0.44 ± 0.04 | 3.5 ± 0.0 | 0.0 ± 0.0 | 1.8 ± 2.5 | 1.5 ± 0.1 |
| logreg | 0.402 ± 0.046 | 0.654 ± 0.026 | 0.81 ± 0.02 | 0.47 ± 0.03 | 0.89 ± 0.08 | 0.54 ± 0.02 | 2.8 ± 0.4 | 3.1 ± 4.4 | 39.2 ± 0.5 | 0.1 ± 0.0 |
| svm | 0.388 ± 0.086 | 0.607 ± 0.036 | 0.87 ± 0.00 | 0.51 ± 0.08 | 0.92 ± 0.04 | 0.57 ± 0.06 | 2.5 ± 0.0 | 0.0 ± 0.0 | 55.4 ± 6.5 | 1.1 ± 0.2 |
| knn | 0.593 ± 0.011 | 0.626 ± 0.024 | 0.62 ± 0.05 | 0.30 ± 0.00 | 0.76 ± 0.02 | 0.40 ± 0.06 | 3.5 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| mlp | 0.416 ± 0.052 | 0.649 ± 0.035 | 0.76 ± 0.01 | 0.43 ± 0.05 | 0.90 ± 0.06 | 0.53 ± 0.00 | 3.5 ± 0.0 | 3.1 ± 4.4 | 33.2 ± 17.0 | 0.6 ± 0.1 |
| stalta | 0.562 ± 0.026 | 0.736 ± 0.007 | 0.75 ± 0.02 | 0.59 ± 0.02 | 0.90 ± 0.02 | 0.68 ± 0.14 | 3.5 ± 0.0 | 6.2 ± 0.0 | 1.8 ± 2.5 | 0.0 ± 0.0 |
| vote | 0.507 ± 0.066 | 0.691 ± 0.040 | 0.79 ± 0.01 | 0.47 ± 0.04 | 0.85 ± 0.02 | 0.51 ± 0.02 | 3.5 ± 0.0 | 0.0 ± 0.0 | 6.4 ± 1.0 | 1.9 ± 0.1 |
| stack | 0.444 ± 0.071 | 0.691 ± 0.041 | 0.82 ± 0.00 | 0.51 ± 0.07 | 0.90 ± 0.02 | 0.61 ± 0.08 | 3.2 ± 0.4 | 3.1 ± 4.4 | 40.9 ± 2.0 | 12.1 ± 0.1 |
| cascade | 0.550 ± 0.059 | 0.698 ± 0.035 | 0.77 ± 0.01 | 0.49 ± 0.05 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 9.2 ± 3.0 | 0.5 ± 0.1 |

Notes: knn ignores sample weights (balance=weighted acts like none)

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| xgb | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| rf | 0.59 | 0.89 | 1.00 | 1.00 | 0.76 | 0.86 | 1.00 | 0.07 | 0.25 | 0.62 | 0.71 |
| logreg | 0.75 | 1.00 | 1.00 | 1.00 | 0.87 | 0.93 | 1.00 | 0.07 | 0.44 | 0.71 | 0.82 |
| svm | 0.81 | 1.00 | 1.00 | 1.00 | 0.90 | 0.96 | 1.00 | 0.07 | 0.31 | 0.83 | 0.89 |
| knn | 0.53 | 0.92 | 1.00 | 1.00 | 0.74 | 0.86 | 1.00 | 0.07 | 0.19 | 0.54 | 0.67 |
| mlp | 0.78 | 1.00 | 1.00 | 1.00 | 0.90 | 0.93 | 1.00 | 0.07 | 0.38 | 0.77 | 0.79 |
| stalta | 0.78 | 1.00 | 1.00 | 1.00 | 0.92 | 0.89 | 1.00 | 0.27 | 0.69 | 0.83 | 0.89 |
| vote | 0.66 | 1.00 | 1.00 | 1.00 | 0.84 | 0.89 | 1.00 | 0.07 | 0.38 | 0.71 | 0.79 |
| stack | 0.78 | 1.00 | 1.00 | 1.00 | 0.90 | 0.93 | 1.00 | 0.07 | 0.50 | 0.92 | 0.86 |
| cascade | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| xgb | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| rf | 1.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| logreg | 39.18 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 |
| svm | 55.41 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| knn | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| mlp | 33.18 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 |
| stalta | 1.76 | 0.00 | 0.00 | 66.67 | 0.00 | 0.00 | 0.00 |
| vote | 6.35 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| stack | 40.94 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 |
| cascade | 9.18 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## hard_negatives

_retrain once with the false alarms the model makes on training noise_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| 1 | 0.598 ± 0.071 | 0.706 ± 0.043 | 0.75 ± 0.01 | 0.45 ± 0.06 | 0.85 ± 0.02 | 0.54 ± 0.02 | 3.5 ± 0.0 | 0.0 ± 0.0 | 1.8 ± 2.5 | 0.9 ± 0.0 |

Notes: hard negatives added: 148; hard negatives added: 168

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| 1 | 0.66 | 1.00 | 1.00 | 1.00 | 0.84 | 0.89 | 1.00 | 0.07 | 0.44 | 0.77 | 0.79 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| 0 | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1 | 1.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## alarm

_E3WS: mean of last 3 windows >= 0.8_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1@0.5 | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.93 ± 0.02 | 0.69 ± 0.08 | 1.5 ± 0.0 | 3.1 ± 4.4 | 222.7 ± 80.4 | 0.7 ± 0.4 |
| 1@0.8 | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.89 ± 0.04 | 0.62 ± 0.06 | 1.5 ± 0.0 | 3.1 ± 4.4 | 42.0 ± 24.5 | 0.7 ± 0.4 |
| 3@0.5 | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.93 ± 0.02 | 0.67 ± 0.08 | 1.5 ± 0.0 | 3.1 ± 4.4 | 85.8 ± 6.5 | 0.7 ± 0.4 |
| 3@0.8 (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| 3@0.9 | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.82 ± 0.02 | 0.47 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 3.5 ± 5.0 | 0.7 ± 0.4 |
| 5@0.8 | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.76 ± 0.02 | 0.42 ± 0.04 | 4.5 ± 0.0 | 0.0 ± 0.0 | 3.5 ± 5.0 | 0.7 ± 0.4 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1@0.5 | 0.84 | 1.00 | 1.00 | 1.00 | 0.92 | 0.96 | 1.00 | 0.26 | 0.56 | 0.92 | 0.89 |
| 1@0.8 | 0.75 | 1.00 | 1.00 | 1.00 | 0.88 | 0.93 | 1.00 | 0.11 | 0.50 | 0.92 | 0.86 |
| 3@0.5 | 0.84 | 1.00 | 1.00 | 1.00 | 0.92 | 0.96 | 1.00 | 0.14 | 0.56 | 0.92 | 0.89 |
| 3@0.8 | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| 3@0.9 | 0.59 | 1.00 | 1.00 | 1.00 | 0.82 | 0.86 | 1.00 | 0.07 | 0.31 | 0.69 | 0.71 |
| 5@0.8 | 0.59 | 0.85 | 1.00 | 1.00 | 0.73 | 0.89 | 1.00 | 0.07 | 0.31 | 0.46 | 0.67 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| 1@0.5 | 222.71 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 |
| 1@0.8 | 42.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 |
| 3@0.5 | 85.76 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 |
| 3@0.8 | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 3@0.9 | 3.53 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 5@0.8 | 3.53 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## split

_'trace' and 'window' leak information; they show how much a wrong split flatters a model_

| level | MCC | PR-AUC | win recall STEAD | win recall in your noise | detected STEAD | detected in your noise | delay s | false alarms/h your noise | false alarms/h STEAD noise | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| event (baseline) | 0.541 ± 0.064 | 0.693 ± 0.043 | 0.78 ± 0.02 | 0.49 ± 0.06 | 0.86 ± 0.04 | 0.56 ± 0.00 | 3.5 ± 0.0 | 0.0 ± 0.0 | 10.6 ± 5.0 | 0.7 ± 0.4 |
| trace | 0.519 ± 0.063 | 0.681 ± 0.062 | 0.76 ± 0.04 | 0.51 ± 0.03 | 0.85 ± 0.06 | 0.61 ± 0.00 | 3.0 ± 0.7 | 0.0 ± 0.0 | 14.1 ± 16.4 | 0.5 ± 0.0 |
| window | 0.628 ± 0.012 | 0.772 ± 0.027 | 0.95 ± 0.04 | 0.52 ± 0.01 | 0.92 ± 0.00 | 0.61 ± 0.04 | 2.5 ± 0.0 | 0.0 ± 0.0 | 6.4 ± 9.1 | 0.5 ± 0.1 |

Share of quakes detected, by situation, mean over seeds:

| level | STEAD SNR <10 | STEAD SNR 10-20 | STEAD SNR 20-30 | STEAD SNR >=30 | M <3 | M 3-4 | M >=4 | your-noise SNR <0 | your-noise SNR 0-5 | your-noise SNR 5-10 | your-noise SNR >=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| event | 0.69 | 1.00 | 1.00 | 1.00 | 0.86 | 0.89 | 1.00 | 0.07 | 0.44 | 0.85 | 0.79 |
| trace | 0.69 | 1.00 | 1.00 | 1.00 | 0.81 | 0.95 | 1.00 | 0.39 | 0.44 | 0.85 | 0.78 |
| window | 0.83 | 1.00 | 1.00 | 1.00 | 0.90 | 0.95 | 1.00 | 0.23 | 0.44 | 0.85 | 0.85 |

False alarms by noise type (per hour, or per 100 episodes of a disturbance), mean over seeds:

| level | per h stead_noise | per h quiet | per 100 footsteps | per 100 truck | per 100 door | per 100 machine | per 100 bump |
|---|---|---|---|---|---|---|---|
| event | 10.59 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| trace | 14.09 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| window | 6.42 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
