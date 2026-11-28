/* run_node.c - run the ESP32 detector code on a computer, for testing.
 *
 * Reads samples from stdin, one per line: ax,ay,az in g (z vertical), 100 per second.
 * Prints one line per scored window: t0,decide,score,alarm,f0,...,f14
 * Used by ondevice/test_parity.py; build with
 *   gcc -O2 -std=c99 -I <folder with the generated headers> run_node.c -lm -o run_node
 */
#include <stdio.h>
#include "node_dsp.h"

static node_t node;

int main(void) {
    double ax, ay, az;
    node_result_t r;
    int k;
    node_init(&node);
    while (scanf("%lf,%lf,%lf", &ax, &ay, &az) == 3) {
        if (node_push(&node, ax, ay, az, &r)) {
            printf("%ld,%ld,%.17g,%d", r.t0, r.decide, r.score, r.alarm);
            for (k = 0; k < N_FEATURES; k++) printf(",%.17g", r.features[k]);
            printf("\n");
        }
    }
    return 0;
}
