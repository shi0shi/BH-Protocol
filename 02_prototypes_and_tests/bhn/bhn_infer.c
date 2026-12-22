/* bhn_infer.c - BHN tiny brain on a chip. Weights live in BH STACK nodes: three 5-bit codes per node
   (code + 15, so 0..30; 31 stays the escape), plus one scale per layer. No malloc, no library. */
#include <stdint.h>
#define NIN 16
#define NHID 8

static int code(const uint16_t *nodes, int i) {          /* i-th 5-bit number, -15..15 */
    uint16_t n = nodes[i / 3];
    return (int)((n >> (10 - 5 * (i % 3))) & 31) - 15;
}

/* x: last 16 seconds of oxygen relative to 16 s ago, already divided by 5.
   nodes: 145 codes in order W1 (16x8), b1 (8), W2 (8), b2 (1). scale: one per layer part.
   Returns 1 when the brain says "leak" (output above the chosen level, given as a logit). */
int bhn_leak(const float x[NIN], const uint16_t *nodes, const float scale[4], float logit_level) {
    float h[NHID], out;
    for (int j = 0; j < NHID; j++) {
        float a = code(nodes, NIN * NHID + j) * scale[1];
        for (int i = 0; i < NIN; i++) a += code(nodes, i * NHID + j) * scale[0] * x[i];
        h[j] = a > 0 ? a : 0;
    }
    out = code(nodes, NIN * NHID + 2 * NHID) * scale[3];
    for (int j = 0; j < NHID; j++) out += code(nodes, NIN * NHID + NHID + j) * scale[2] * h[j];
    return out > logit_level;
}
