/* node_dsp.h - the on-node earthquake detector, sample by sample.
 *
 * C copy of ondevice/node_dsp.py. Both must stay the same: ondevice/test_parity.py
 * compiles this file on your computer and checks that it gives the same windows,
 * features and scores as the Python version.
 *
 * Needs two generated headers in the same folder (written by ondevice/export_esp32.py):
 *   detector_config.h  filter coefficients, trigger settings, window length, threshold
 *   model.h            the XGBoost trees as tables, and model_score()
 *
 * Use:
 *   static node_t node;            // big (ring buffers), so not on the stack
 *   node_init(&node);
 *   node_result_t r;
 *   if (node_push(&node, ax_g, ay_g, az_g, &r)) { ... r.score, r.alarm ... }
 * Call node_push once per sample, 100 times a second, with acceleration in g
 * (z vertical). It returns 1 when a window has been scored.
 */
#ifndef NODE_DSP_H
#define NODE_DSP_H

#include <math.h>
#include "detector_config.h"
#include "model.h"

#define NODE_PI 3.14159265358979323846

typedef struct {
    long t0;                     /* first sample of the window */
    long decide;                 /* sample at which the decision was made */
    double features[N_FEATURES];
    double score;                /* model probability of a quake, 0..1 */
    int alarm;                   /* 1 if score >= THRESHOLD and outside the hold-off */
} node_result_t;

typedef struct {
    long i;                      /* index of the current sample */
    int have_offset;
    double offset[3];
    double zi[3][N_SOS][2];      /* filter state, per axis and section */
    double sta, lta, vel, disp;
    /* ring buffers holding the last WINDOW_N samples */
    double rb_bp[WINDOW_N][3], rb_cf[WINDOW_N], rb_ratio[WINDOW_N];
    double rb_vel[WINDOW_N], rb_disp[WINDOW_N], rb_lta[WINDOW_N];
    int head;                    /* where the next sample goes */
    int state;                   /* trigger mode: 0 armed, 1 collecting, 2 waiting for ratio < TRIG_OFF */
    long t0;
    long last_alarm;
} node_t;

static void node_init(node_t *s) {
    int a, k;
    s->i = 0;
    s->have_offset = 0;
    for (a = 0; a < 3; a++) {
        s->offset[a] = 0.0;
        for (k = 0; k < N_SOS; k++) { s->zi[a][k][0] = 0.0; s->zi[a][k][1] = 0.0; }
    }
    s->sta = s->lta = s->vel = s->disp = 0.0;
    s->head = 0;
    s->state = 0;
    s->t0 = -1;
    s->last_alarm = -1000000000L;
}

/* Same operation order as scipy.signal.sosfilt. */
static double node_sos(double zi[N_SOS][2], double x) {
    int k;
    for (k = 0; k < N_SOS; k++) {
        double y = SOS[k][0] * x + zi[k][0];
        zi[k][0] = SOS[k][1] * x - SOS[k][4] * y + zi[k][1];
        zi[k][1] = SOS[k][2] * x - SOS[k][5] * y;
        x = y;
    }
    return x;
}

static void node_features(const node_t *s, double *f) {
    const int n = WINDOW_N, half = WINDOW_N / 2;
    double peak_cf = -1.0, sz2 = 0.0, sh2 = 0.0, sz4 = 0.0, scf = 0.0, max_r = -1.0;
    double max_u = 0.0, su2 = 0.0, sv2 = 0.0, s_first = 0.0, s_second = 0.0, sdz2 = 0.0;
    double prev_z = 0.0, mz2, mh2;
    int k, arg = 0, zc = 0, above = 0;
    for (k = 0; k < n; k++) {
        int j = (s->head + k) % n;                 /* oldest sample first */
        double x = s->rb_bp[j][0], y = s->rb_bp[j][1], z = s->rb_bp[j][2];
        double cf = s->rb_cf[j], u = s->rb_disp[j], v = s->rb_vel[j];
        if (cf > peak_cf) { peak_cf = cf; arg = k; }
        if (s->rb_ratio[j] > max_r) max_r = s->rb_ratio[j];
        if (fabs(u) > max_u) max_u = fabs(u);
        sz2 += z * z;
        sh2 += x * x + y * y;
        sz4 += z * z * z * z;
        scf += cf;
        su2 += u * u;
        sv2 += v * v;
        if (k < half) s_first += cf; else s_second += cf;
        if (k > 0) {
            if (prev_z * z < 0) zc++;
            sdz2 += (z - prev_z) * (z - prev_z);
        }
        prev_z = z;
    }
    for (k = 0; k < n; k++) {
        if (s->rb_cf[(s->head + k) % n] >= 0.25 * peak_cf) above++;
    }
    mz2 = sz2 / n;
    mh2 = sh2 / n;
    {
        int j0 = s->head % n;                      /* first sample of the window */
        double tc = 2 * NODE_PI * sqrt(su2 / (sv2 + 1e-20));
        f[0] = log10(sqrt(peak_cf) + 1e-9);
        f[1] = log10(sqrt(mz2) + 1e-9);
        f[2] = log10(sqrt(mh2) + 1e-9);
        f[3] = log10((mz2 + NODE_EPS) / (0.5 * mh2 + NODE_EPS));
        f[4] = log10(s->rb_ratio[j0] + NODE_EPS);
        f[5] = log10(max_r + NODE_EPS);
        f[6] = log10((scf / n + NODE_EPS) / (s->rb_lta[j0] + NODE_EPS));
        f[7] = log10(max_u + 1e-9);
        f[8] = tc < 10.0 ? tc : 10.0;
        f[9] = (double)zc * FS / n;
        f[10] = (sz4 / n) / (mz2 * mz2 + 1e-24);
        f[11] = log10((s_second + NODE_EPS) / (s_first + NODE_EPS));
        f[12] = (double)arg / n;
        f[13] = (double)above / n;
        f[14] = sqrt(sdz2 / (n - 1)) / (2 * NODE_PI * sqrt(mz2) + 1e-20) * FS;
    }
}

static int node_push(node_t *s, double ax, double ay, double az, node_result_t *out) {
    double in[3] = {ax, ay, az}, bp[3], cf, ratio;
    long i = s->i;
    int a, scored = 0, h = s->head;

    if (!s->have_offset) {   /* remove gravity and offsets at start-up */
        for (a = 0; a < 3; a++) s->offset[a] = in[a];
        s->have_offset = 1;
    }
    for (a = 0; a < 3; a++) bp[a] = node_sos(s->zi[a], in[a] - s->offset[a]);
    cf = bp[0] * bp[0] + bp[1] * bp[1] + bp[2] * bp[2];
    s->sta = STA_B * cf + STA_C * s->sta;
    s->lta = LTA_B * cf + LTA_C * s->lta;
    ratio = s->sta / (s->lta + NODE_EPS);
    s->vel = INT_B * (bp[2] * G_CM) + LEAK * s->vel;
    s->disp = INT_B * s->vel + LEAK * s->disp;

    for (a = 0; a < 3; a++) s->rb_bp[h][a] = bp[a];
    s->rb_cf[h] = cf;
    s->rb_ratio[h] = ratio;
    s->rb_vel[h] = s->vel;
    s->rb_disp[h] = s->disp;
    s->rb_lta[h] = s->lta;
    s->head = (h + 1) % WINDOW_N;

#if MODE_SCAN
    if (i >= WARMUP_N + WINDOW_N - 1 && (i - WINDOW_N + 1 - WARMUP_N) % STEP_N == 0) {
        out->t0 = i - WINDOW_N + 1;
        scored = 1;
    }
#else
    if (s->state == 2) {
        if (ratio < TRIG_OFF) s->state = 0;
    } else if (s->state == 0) {
        if (i >= WARMUP_N && ratio >= TRIG_ON) { s->state = 1; s->t0 = i; }
    }
    if (s->state == 1 && i == s->t0 + WINDOW_N - 1) {
        out->t0 = s->t0;
        s->state = 2;
        scored = 1;
    }
#endif
    if (scored) {
        out->decide = i;
        node_features(s, out->features);
        out->score = model_score(out->features);
        out->alarm = 0;
        if (out->score >= THRESHOLD && i - s->last_alarm >= HOLDOFF_N) {
            out->alarm = 1;
            s->last_alarm = i;
        }
    }
    s->i = i + 1;
    return scored;
}

#endif
