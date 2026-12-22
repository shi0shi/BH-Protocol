/* bhi_core.c - BH Image (.bhi) pixel coder, v1 (Oct 21, 2026).
 *
 * Each pixel is GUESSED from its neighbours (left, up, up-left, up-right), and only the miss is sent
 * (dark matter: the guess costs nothing). Two modes:
 *   X = 0  EXACT   : every pixel comes back bit-for-bit (lossless, like PNG)
 *   X > 0  PROMISE : every pixel is within X of the original, guaranteed (BH promise rule)
 *                    misses are rounded to steps of 2X+1, so the error can never pass X.
 * Colour BOND (Shio's bonding idea, applied where it should pay): green is sent first; red and blue
 * reuse green's miss ("how they differ from green"), so shared light/shadow is only paid for once.
 * Misses are packed with an adaptive binary range coder (same family as LZMA), with contexts chosen by
 * how busy the neighbourhood is (smooth areas learn to expect small misses).
 * Build: gcc -O2 -shared -fPIC -o libbhi.so bhi_core.c
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PBITS 11
#define PMAX (1 << PBITS)
#define MOVE 5
#define NACT 8
#define NK 12

typedef struct { uint64_t low; uint32_t range; uint8_t cache; uint64_t csize; uint8_t *out; size_t pos, cap; } Enc;
typedef struct { uint32_t range, code; const uint8_t *in; size_t pos, len; } Dec;

static void put(Enc *e, uint8_t b) { if (e->pos < e->cap) e->out[e->pos] = b; e->pos++; }
static void shift_low(Enc *e) {
    if ((uint32_t)e->low < 0xFF000000u || (e->low >> 32) != 0) {
        uint8_t t = e->cache;
        do { put(e, (uint8_t)(t + (uint8_t)(e->low >> 32))); t = 0xFF; } while (--e->csize != 0);
        e->cache = (uint8_t)(e->low >> 24);
    }
    e->csize++;
    e->low = (e->low & 0x00FFFFFFu) << 8;
}
static void enc_bit(Enc *e, uint16_t *p, int bit) {
    uint32_t bound = (e->range >> PBITS) * (*p);
    if (!bit) { e->range = bound; *p += (PMAX - *p) >> MOVE; }
    else { e->low += bound; e->range -= bound; *p -= *p >> MOVE; }
    while (e->range < (1u << 24)) { e->range <<= 8; shift_low(e); }
}
static uint8_t get(Dec *d) { return d->pos < d->len ? d->in[d->pos++] : 0; }
static int dec_bit(Dec *d, uint16_t *p) {
    uint32_t bound = (d->range >> PBITS) * (*p); int bit;
    if (d->code < bound) { d->range = bound; *p += (PMAX - *p) >> MOVE; bit = 0; }
    else { d->code -= bound; d->range -= bound; *p -= *p >> MOVE; bit = 1; }
    while (d->range < (1u << 24)) { d->range <<= 8; d->code = (d->code << 8) | get(d); }
    return bit;
}

typedef struct { uint16_t unary[3][NACT][NK + 1]; uint16_t mant[3][NK][NK]; uint16_t sign[3][NACT]; } Model;
static void model_init(Model *m) {
    uint16_t *p = (uint16_t *)m; for (size_t i = 0; i < sizeof(Model) / 2; i++) p[i] = PMAX / 2;
}

static int act_class(int a) {
    static const int lim[NACT - 1] = {0, 2, 5, 9, 16, 30, 60};
    for (int i = 0; i < NACT - 1; i++) if (a <= lim[i]) return i;
    return NACT - 1;
}
static inline int med(int a, int b, int c) {
    int mx = a > b ? a : b, mn = a < b ? a : b;
    if (c >= mx) return mn; if (c <= mn) return mx; return a + b - c;
}
static inline int clamp(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

/* neighbours from the reconstructed plane r (w x h), channel stride ch, offset k */
static inline void nb(const uint8_t *r, int w, int ch, int k, int x, int y, int *A, int *B, int *C, int *D) {
    #define P(xx, yy) r[((yy) * w + (xx)) * ch + k]
    if (y == 0) { int a = x ? P(x - 1, 0) : 128; *A = *B = *C = *D = a; return; }
    int b = P(x, y - 1);
    *A = x ? P(x - 1, y) : b;
    *B = b;
    *C = x ? P(x - 1, y - 1) : b;
    *D = (x + 1 < w) ? P(x + 1, y - 1) : b;
    #undef P
}

/* code one quantized miss q (signed) */
static void put_miss(Enc *e, Model *m, int ch, int act, int q) {
    int s = q < 0; unsigned u = (unsigned)(s ? -q : q);         /* magnitude, then sign */
    unsigned v = u + 1; int k = 0; while ((v >> (k + 1)) != 0) k++;
    for (int i = 0; i < k; i++) enc_bit(e, &m->unary[ch][act][i < NK ? i : NK], 1);
    enc_bit(e, &m->unary[ch][act][k < NK ? k : NK], 0);
    for (int i = k - 1; i >= 0; i--) enc_bit(e, &m->mant[ch][k < NK ? k : NK - 1][i < NK ? i : NK - 1], (v >> i) & 1);
    if (u) enc_bit(e, &m->sign[ch][act], s);
}
static int get_miss(Dec *d, Model *m, int ch, int act) {
    int k = 0; while (dec_bit(d, &m->unary[ch][act][k < NK ? k : NK])) k++;
    unsigned v = 1;
    for (int i = k - 1; i >= 0; i--) v = (v << 1) | dec_bit(d, &m->mant[ch][k < NK ? k : NK - 1][i < NK ? i : NK - 1]);
    int u = (int)v - 1;
    if (u && dec_bit(d, &m->sign[ch][act])) u = -u;
    return u;
}

/* one shared walk for encode and decode, so both sides make the same guesses */
static int walk(const uint8_t *img, uint8_t *rec, int w, int h, int chans, int X, int bond,
                Enc *e, Dec *d) {
    Model *m = (Model *)malloc(sizeof(Model)); if (!m) return -1; model_init(m);
    int step = 2 * X + 1;
    static const int order[3] = {1, 0, 2};                       /* G first, then R, then B */
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int gmiss = 0;
            for (int oi = 0; oi < chans; oi++) {
                int k = chans == 3 ? order[oi] : 0, cm = chans == 3 ? oi : 0;
                int A, B, C, D; nb(rec, w, chans, k, x, y, &A, &B, &C, &D);
                int pred = med(A, B, C);
                if (bond && chans == 3 && oi > 0) pred = clamp(pred + gmiss);
                int act = act_class(abs(D - B) + abs(B - C) + abs(C - A));
                int q, r;
                size_t idx = ((size_t)y * w + x) * chans + k;
                if (e) {
                    int err = img[idx] - pred;
                    q = err >= 0 ? (err + X) / step : -((-err + X) / step);
                    put_miss(e, m, cm, act, q);
                } else {
                    q = get_miss(d, m, cm, act);
                }
                r = clamp(pred + q * step);
                rec[idx] = (uint8_t)r;
                if (oi == 0) gmiss = r - med(A, B, C);
            }
        }
    free(m);
    return 0;
}

/* returns compressed size (may exceed cap: then call again with a bigger buffer) */
size_t bhi_encode(const uint8_t *img, int w, int h, int chans, int X, int bond, uint8_t *out, size_t cap) {
    Enc e = {0, 0xFFFFFFFFu, 0, 1, out, 0, cap};
    uint8_t *rec = (uint8_t *)calloc((size_t)w * h * chans, 1);
    walk(img, rec, w, h, chans, X, bond, &e, NULL);
    for (int i = 0; i < 5; i++) shift_low(&e);
    free(rec);
    return e.pos;
}
int bhi_decode(const uint8_t *in, size_t len, int w, int h, int chans, int X, int bond, uint8_t *out) {
    Dec d = {0xFFFFFFFFu, 0, in, 0, len};
    for (int i = 0; i < 5; i++) d.code = (d.code << 8) | get(&d);
    return walk(NULL, out, w, h, chans, X, bond, NULL, &d);
}
