/* bhcore.c - BH core v2 (Oct 21, 2026). One C library for .bhi v2 pictures and .bhv video.
 *
 * Parts (each is used by bhi2.py / bhv.py; nothing here uses floating point, so every machine and
 * the JavaScript viewer rebuild exactly the same pixels):
 *   1. Adaptive binary range coder (LZMA family), two learning speeds per bit.
 *   2. PIXEL / FIX-UP coder ("bhp_"): the promise layer. Every sample is guessed, only the miss is sent,
 *      rounded to steps of 2X+1 so no sample can ever be off by more than X (X = 0: exact).
 *      - with no base: guess from neighbours (blend of 8 guessers, weighted by how well each did nearby,
 *        plus bias correction): this is the exact / small-X picture coder.
 *      - with a base picture (wavelet, teacher, grain, H.264, or last frame moved by motion vectors):
 *        only the places where the base breaks the promise get a fix ("fix-up layer").
 *      - colour bond: red and blue reuse green's miss; block skip flags (dark matter: "still within X");
 *      - strips (survival dial): each strip can be decoded on its own, with its own check in the file.
 *   3. WAVELET base coder ("bhw_"): integer 9/7 lifting (block-free: no 8x8 grid to blend), YCoCg colour,
 *      dead-zone quantizer, context coder that also looks at the parent band and at luma (colour bond).
 *   4. Small integer map coder ("bhint_"), motion search + motion copy at half-pixel ("bh_me", "bh_mc").
 * Build: gcc -O2 -shared -fPIC -o libbhcore.so bhcore.c
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ============================ 1. range coder ============================ */
typedef struct { uint16_t a, b; } P2;               /* P(bit = 0) in 1/65536: fast (a) and slow (b) learner */
static inline uint32_t p2_get(const P2 *p) { return ((uint32_t)p->a + p->b) >> 1; }
static inline void p2_upd(P2 *p, int bit) {
    if (bit) { p->a -= p->a >> 4; p->b -= p->b >> 7; }
    else { p->a += (65536 - p->a) >> 4; p->b += (65536 - p->b) >> 7; }
}
static void p2_fill(P2 *p, size_t n) { for (size_t i = 0; i < n; i++) { p[i].a = 32768; p[i].b = 32768; } }

typedef struct {
    int mode;                                       /* 0 encode, 1 decode, 2 simulate (encode without output) */
    uint64_t low; uint32_t range; uint8_t cache; uint64_t csize; uint8_t *out; size_t pos, cap;
    uint32_t code; const uint8_t *in; size_t ipos, len;
} Cod;

static void put(Cod *c, uint8_t b) { if (c->pos < c->cap) c->out[c->pos] = b; c->pos++; }
static void shift_low(Cod *c) {
    if ((uint32_t)c->low < 0xFF000000u || (c->low >> 32) != 0) {
        uint8_t t = c->cache;
        do { put(c, (uint8_t)(t + (uint8_t)(c->low >> 32))); t = 0xFF; } while (--c->csize != 0);
        c->cache = (uint8_t)(c->low >> 24);
    }
    c->csize++;
    c->low = (c->low & 0x00FFFFFFu) << 8;
}
static uint8_t get(Cod *c) { return c->ipos < c->len ? c->in[c->ipos++] : 0; }
static void cod_enc(Cod *c, uint8_t *out, size_t cap, int sim) {
    memset(c, 0, sizeof(*c)); c->mode = sim ? 2 : 0; c->range = 0xFFFFFFFFu; c->csize = 1; c->out = out; c->cap = cap;
}
static void cod_dec(Cod *c, const uint8_t *in, size_t len) {
    memset(c, 0, sizeof(*c)); c->mode = 1; c->range = 0xFFFFFFFFu; c->in = in; c->len = len;
    for (int i = 0; i < 5; i++) c->code = (c->code << 8) | get(c);
}
static void cod_flush(Cod *c) { if (c->mode == 0) for (int i = 0; i < 5; i++) shift_low(c); }

static int cbit(Cod *c, P2 *p, int bit) {
    if (c->mode == 2) return bit;
    uint32_t bound = (c->range >> 16) * p2_get(p);
    if (c->mode == 0) {
        if (!bit) c->range = bound; else { c->low += bound; c->range -= bound; }
        while (c->range < (1u << 24)) { c->range <<= 8; shift_low(c); }
    } else {
        if (c->code < bound) { c->range = bound; bit = 0; } else { c->code -= bound; c->range -= bound; bit = 1; }
        while (c->range < (1u << 24)) { c->range <<= 8; c->code = (c->code << 8) | get(c); }
    }
    p2_upd(p, bit);
    return bit;
}
/* unsigned number: unary exponent (contexts ue[0..nue-1]) + mantissa bits (contexts um[k*nue + i]) */
static unsigned c_uint(Cod *c, P2 *ue, int nue, P2 *um, unsigned u) {
    int k = 0;
    if (c->mode != 1) {
        unsigned v = u + 1; while ((v >> (k + 1)) != 0) k++;
        for (int i = 0; i < k; i++) cbit(c, &ue[i < nue - 1 ? i : nue - 1], 1);
        cbit(c, &ue[k < nue - 1 ? k : nue - 1], 0);
        for (int i = k - 1; i >= 0; i--) cbit(c, &um[(k < nue ? k : nue - 1) * nue + (i < nue ? i : nue - 1)], (v >> i) & 1);
        return u;
    }
    while (k < 24 && cbit(c, &ue[k < nue - 1 ? k : nue - 1], 0)) k++;
    unsigned v = 1;
    for (int i = k - 1; i >= 0; i--) v = (v << 1) | (unsigned)cbit(c, &um[(k < nue ? k : nue - 1) * nue + (i < nue ? i : nue - 1)], 0);
    return v - 1;
}

static inline int clamp255(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }
static inline int iabs(int v) { return v < 0 ? -v : v; }
static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int imax(int a, int b) { return a > b ? a : b; }
/* floor(a / b) for b > 0, also for negative a (same in JavaScript with Math.floor) */
static inline int64_t fdiv(int64_t a, int64_t b) { int64_t q = a / b; if ((a % b) != 0 && a < 0) q--; return q; }
static inline int med3(int a, int b, int c) {
    int mx = a > b ? a : b, mn = a < b ? a : b;
    if (c >= mx) return mn; if (c <= mn) return mx; return a + b - c;
}

/* ===================== 2. pixel / fix-up coder (promise layer) ===================== */
#define NCLS 16
#define NK 14
#define NBG 4
#define NPRED 8
#define MBITS 20          /* F_MATCH table: 2^20 entries */
#define NBIAS 125

/* flags */
#define F_BOND 1          /* red/blue ride on green's miss */
#define F_SPATIAL 2       /* with a base: also guess the base's error from the neighbours */
#define F_BLOCKSKIP 4     /* 8x8 "all still within X" flags (dark matter) */
#define F_CARRY_STATE 8   /* strips share learning (declared link to the strip above) */
#define F_CARRY_ROW 16    /* strips look at the last row of the strip above (declared link) */
#define F_HIDDEN 32       /* TEST ONLY: decoder ignores missing strips (undeclared link) */
#define F_NOBLEND 64      /* TEST ONLY: plain MED guess, no blending */
#define F_NOBIAS 128      /* TEST ONLY: no bias correction */
#define F_MATCH 256       /* Oct 22: match memory: if this exact neighbourhood was seen before (same strip) and what came next
                             there was right the last time(s), guess that and code with its own odds (screens: repeated
                             letters and icons; like an LZ copy, but sample by sample). Used only when it pays. */
#define F_MATCH0 512      /* with F_MATCH: use the match as soon as the neighbourhood was seen once before (best for exact
                             screens; F_MATCH alone waits until the match was right once, best with a promise X > 0) */
#define F_MATCHPX 1024    /* with F_MATCH: the neighbourhood is the whole pixels around (all channels, 5 neighbours) plus the
                             channels of this pixel already sent (best for coloured text and tables) */

typedef struct {
    P2 zero[3][NCLS][NBG][2];
    P2 ue[3][NCLS][NK];
    P2 um[3][NK * NK];
    P2 sign[3][2][9];
    P2 blk[4];
} PModel;
#define PMODEL_N (sizeof(PModel) / sizeof(P2))

static const int CLS_T[NCLS - 1] = {0, 1, 2, 4, 6, 9, 13, 18, 25, 35, 50, 70, 100, 140, 200};
static inline int cls_of(int v) { for (int i = 0; i < NCLS - 1; i++) if (v <= CLS_T[i]) return i; return NCLS - 1; }

typedef struct {
    int w, h, ch, X, step, flags, srows, nbx;
    const uint8_t *img, *base, *hint; uint8_t *rec;
    int16_t *E; uint16_t *sq; int8_t *sg; int16_t *qv;
    uint16_t *perr;                 /* [2 rows][w][ch][NPRED] */
    int32_t bsum[3][NBIAS], bcnt[3][NBIAS];
    PModel m;
    uint8_t *bflag;                 /* block skip flags, [nby][nbx] */
    uint32_t *mtab;                 /* F_MATCH: hash of a neighbourhood -> where it was seen last (sample index + 1) */
    int16_t *mval;                  /* F_MATCH: the value the guessers aimed at, per sample */
    uint8_t *mconf;                 /* F_MATCH: how many times in a row this neighbourhood's match was right (0-3) */
    P2 mz[3][4][NBG];               /* F_MATCH: odds of "a miss" when the match is used, by confidence */
} PS;

static const int ORDER3[3] = {1, 0, 2};

static void ps_reset_state(PS *s, const uint16_t *init) {
    if (init) { P2 *p = (P2 *)&s->m; for (size_t i = 0; i < PMODEL_N; i++) { p[i].a = init[2 * i]; p[i].b = init[2 * i + 1]; } }
    else p2_fill((P2 *)&s->m, PMODEL_N);
    memset(s->bsum, 0, sizeof(s->bsum)); memset(s->bcnt, 0, sizeof(s->bcnt));
    if (s->mtab) { memset(s->mtab, 0, sizeof(uint32_t) << MBITS); memset(s->mconf, 0, (size_t)1 << MBITS); }
    p2_fill(&s->mz[0][0][0], 3 * 4 * NBG);
}

static inline int q5(int d, int t1, int t2) { return d < -t2 ? 0 : d < -t1 ? 1 : d <= t1 ? 2 : d <= t2 ? 3 : 4; }

/* code (or decode, or simulate) one strip: rows [y0, y1) */
static void ps_strip(PS *s, Cod *c, int y0, int y1, int top_is_edge) {
    const int w = s->w, ch = s->ch, X = s->X, step = s->step, base_on = s->base != NULL;
    const int dflt = base_on ? 0 : 128;
    const int t1 = step + 1, t2 = 4 * step + 8;
    const int npred = NPRED;
    const int mthr = (s->flags & F_MATCH0) ? 0 : 1;
    for (int y = y0; y < y1; y++) {
        const int top = (y == 0) || (top_is_edge && y == y0);
        const int have2 = !top && !(y - 1 == 0) && !(top_is_edge && y - 1 == y0);
        uint16_t *pe_cur = s->perr + (size_t)(y & 1) * w * ch * NPRED;
        uint16_t *pe_up = s->perr + (size_t)((y + 1) & 1) * w * ch * NPRED;
        /* block skip flags for this band */
        if ((s->flags & F_BLOCKSKIP) && ((y - y0) % 8 == 0)) {
            int by = y / 8;
            for (int bx = 0; bx < s->nbx; bx++) {
                int l = bx ? s->bflag[by * s->nbx + bx - 1] : 0;
                int u = (by > 0 && !(top_is_edge && y == y0)) ? s->bflag[(by - 1) * s->nbx + bx] : 0;
                uint8_t *f = &s->bflag[by * s->nbx + bx];
                *f = (uint8_t)cbit(c, &s->m.blk[l + 2 * u], *f);
            }
        }
        for (int x = 0; x < w; x++) {
            int gq = 0, gsq = 0;
            int skip = (s->flags & F_BLOCKSKIP) ? s->bflag[(y / 8) * s->nbx + x / 8] : 0;
            for (int oi = 0; oi < ch; oi++) {
                const int k = ch == 3 ? ORDER3[oi] : 0, cm = ch == 3 ? oi : 0;
                const size_t i = ((size_t)y * w + x) * ch + k;
                const int cval = base_on ? s->base[i] : 0;
                /* neighbours in the error domain (E = rec - base, or rec when there is no base) */
                int A, B, C, D, NN, WW;
                /* colour bond: red and blue are guessed as "green + (their difference from green)" */
                const int dif = (s->flags & F_BOND) && cm > 0;
                const int kg = 1;
                #define EV(xx, yy) (s->E[((size_t)(yy) * w + (xx)) * ch + k] - (dif ? s->E[((size_t)(yy) * w + (xx)) * ch + kg] : 0))
                if (top) {
                    A = x ? EV(x - 1, y) : (dif ? 0 : dflt); B = C = D = A; NN = A;
                } else {
                    B = EV(x, y - 1);
                    A = x ? EV(x - 1, y) : B;
                    C = x ? EV(x - 1, y - 1) : B;
                    D = (x + 1 < w) ? EV(x + 1, y - 1) : B;
                    NN = have2 ? EV(x, y - 2) : B;
                }
                WW = x > 1 ? EV(x - 2, y) : A;
                #undef EV
                int pe = 0, cls, sctx;
                int p[NPRED];
                const int spatial = !base_on || (s->flags & F_SPATIAL);
                uint32_t mh = 0;
                if (s->mtab) {      /* match guesser: same neighbourhood seen before -> what came next there */
                    uint32_t hh = (uint32_t)(A & 1023) * 0x9E3779B1u;
                    hh = (hh ^ (uint32_t)(B & 1023)) * 0x85EBCA77u; hh = (hh ^ (uint32_t)(C & 1023)) * 0xC2B2AE3Du;
                    hh = (hh ^ (uint32_t)(D & 1023)) * 0x27D4EB2Fu; hh = (hh ^ (uint32_t)(WW & 1023)) * 0x165667B1u;
                    hh = (hh ^ (uint32_t)(NN & 1023)) * 0x9E3779B1u; hh = (hh ^ (uint32_t)k) * 0x85EBCA77u;
                    mh = (hh ^ (hh >> 15)) >> (32 - MBITS);
                    if (s->flags & F_MATCHPX) {     /* whole-pixel neighbourhood: all channels + this pixel's channels so far */
                        hh = 0x12345u + (uint32_t)k * 0x9E3779B1u;
                        for (int c2 = 0; c2 < ch; c2++) {
                            int a_ = x ? s->E[((size_t)y * w + x - 1) * ch + c2] : 0;
                            int b_ = !top ? s->E[((size_t)(y - 1) * w + x) * ch + c2] : a_;
                            int c_ = (!top && x) ? s->E[((size_t)(y - 1) * w + x - 1) * ch + c2] : b_;
                            int d_ = (!top && x + 1 < w) ? s->E[((size_t)(y - 1) * w + x + 1) * ch + c2] : b_;
                            int e_ = x > 1 ? s->E[((size_t)y * w + x - 2) * ch + c2] : a_;
                            hh = (hh ^ (uint32_t)(a_ & 1023)) * 0x85EBCA77u; hh ^= hh >> 13;
                            hh = (hh ^ (uint32_t)(b_ & 1023)) * 0xC2B2AE3Du; hh ^= hh >> 13;
                            hh = (hh ^ (uint32_t)(c_ & 1023)) * 0x27D4EB2Fu; hh ^= hh >> 13;
                            hh = (hh ^ (uint32_t)(d_ & 1023)) * 0x165667B1u; hh ^= hh >> 13;
                            hh = (hh ^ (uint32_t)(e_ & 1023)) * 0x9E3779B1u; hh ^= hh >> 13;
                        }
                        if (ch == 3) for (int oj = 0; oj < oi; oj++) {
                            hh = (hh ^ (uint32_t)(s->E[((size_t)y * w + x) * ch + ORDER3[oj]] & 1023)) * 0x85EBCA77u; hh ^= hh >> 13;
                        }
                        mh = (hh ^ (hh >> 15)) >> (32 - MBITS);
                    }
                }
                if (spatial) {
                    p[0] = A; p[1] = B; p[2] = A + B - C; p[3] = med3(A, B, C);
                    p[4] = A + D - B; p[5] = (A + D + 1) >> 1; p[6] = 2 * B - NN; p[7] = 2 * A - WW;
                    if ((s->flags & F_NOBLEND) || dif) pe = p[3];   /* MED for the colour differences: tested best */
                    else {
                        int64_t num = 0, den = 0;
                        for (int j = 0; j < npred; j++) {
                            int e = 0;
                            if (x) e += 2 * pe_cur[((size_t)(x - 1) * ch + k) * NPRED + j];
                            if (!top) {
                                e += 2 * pe_up[((size_t)x * ch + k) * NPRED + j];
                                if (x) e += pe_up[((size_t)(x - 1) * ch + k) * NPRED + j];
                                if (x + 1 < w) e += pe_up[((size_t)(x + 1) * ch + k) * NPRED + j];
                            }
                            int64_t wt = ((int64_t)1 << 30) / ((int64_t)(e + 1) * (e + 1));
                            num += wt * p[j]; den += wt;
                        }
                        pe = (int)fdiv(2 * num + den, 2 * den);
                    }
                }
                int bctx = (q5(D - B, t1, t2) * 5 + q5(B - C, t1, t2)) * 5 + q5(C - A, t1, t2);
                if (spatial && !(s->flags & F_NOBIAS) && s->bcnt[cm][bctx] > 0)
                    pe += (int)fdiv(2 * (int64_t)s->bsum[cm][bctx] + s->bcnt[cm][bctx], 2 * (int64_t)s->bcnt[cm][bctx]);
                int mconf = -1, mpred = 0;          /* F_MATCH: use the match if it was right last time here */
                if (s->mtab && s->mtab[mh]) {
                    mpred = s->mval[s->mtab[mh] - 1];
                    if (s->mconf[mh] >= mthr) { mconf = s->mconf[mh]; pe = mpred; }
                }
                const int eg = dif ? s->E[((size_t)y * w + x) * ch + kg] : 0;   /* green's value here (already sent) */
                const int pred = clamp255(cval + pe + eg);
                /* context: how surprising the neighbourhood has been */
                {
                    int sA = 0, sB = 0, sC = 0, sD = 0;
                    #define SQ(xx, yy) s->sq[((size_t)(yy) * w + (xx)) * ch + k]
                    if (x) sA = SQ(x - 1, y);
                    if (!top) { sB = SQ(x, y - 1); sC = x ? SQ(x - 1, y - 1) : sB; sD = (x + 1 < w) ? SQ(x + 1, y - 1) : sB; }
                    else { sB = sC = sD = sA; }
                    #undef SQ
                    int eps = 2 * sA + 2 * sB + sC + sD + iabs(A - C) + iabs(B - C) + iabs(B - D);
                    if ((s->flags & F_BOND) && cm > 0) eps += 2 * gsq;
                    cls = cls_of(eps / step);
                    int sa = 0, sb = 0;
                    if (x) sa = s->sg[((size_t)y * w + x - 1) * ch + k];
                    if (!top) sb = s->sg[((size_t)(y - 1) * w + x) * ch + k];
                    sctx = (sa + 1) * 3 + (sb + 1);
                }
                int bg = 0;
                if (base_on) {
                    const uint8_t *bp = s->base;
                    int xl = x ? x - 1 : x, xr = x + 1 < w ? x + 1 : x, yu = y ? y - 1 : y, yd = y + 1 < s->h ? y + 1 : y;
                    int g = iabs(bp[((size_t)y * w + xr) * ch + k] - bp[((size_t)y * w + xl) * ch + k]) +
                            iabs(bp[((size_t)yd * w + x) * ch + k] - bp[((size_t)yu * w + x) * ch + k]);
                    bg = g < 8 ? 0 : g < 24 ? 1 : g < 64 ? 2 : 3;
                }
                int hint = 0;
                if ((s->flags & F_BOND) && cm > 0) hint = gq;
                else if (s->hint) hint = s->hint[i] != 0;
                /* the miss, rounded to steps of 2X+1 */
                int q;
                if (c->mode != 1) {
                    int err = s->img[i] - pred;
                    q = err >= 0 ? (err + X) / step : -((-err + X) / step);
                    if (skip && q != 0) q = 0;  /* never happens: flags are set from a dry run */
                } else q = 0;
                if (!skip) {
                    int nz = cbit(c, mconf >= 0 ? &s->mz[cm][mconf][bg] : &s->m.zero[cm][cls][bg][hint], q != 0);
                    if (nz) {
                        unsigned u = c_uint(c, s->m.ue[cm][cls], NK, s->m.um[cm], (unsigned)(iabs(q) - 1)) + 1;
                        int neg = cbit(c, &s->m.sign[cm][cls > 5][sctx], q < 0);
                        if (c->mode == 1) q = neg ? -(int)u : (int)u;
                    } else q = 0;
                }
                int r = clamp255(pred + q * step);
                s->rec[i] = (uint8_t)r;
                const int Ev = r - cval;
                s->E[i] = (int16_t)Ev;
                const int Dv = Ev - eg;          /* the value the guessers were aiming at */
                const int sur = r - pred;
                s->sq[i] = (uint16_t)iabs(sur);
                s->sg[i] = (int8_t)(q > 0 ? 1 : q < 0 ? -1 : 0);
                if (s->qv) s->qv[i] = (int16_t)q;
                if (spatial) {
                    uint16_t *pp = &pe_cur[((size_t)x * ch + k) * NPRED];
                    for (int j = 0; j < npred; j++) { int d = iabs(Dv - p[j]); pp[j] = (uint16_t)(d > 65535 ? 65535 : d); }
                    if (!(s->flags & F_NOBIAS)) {
                        s->bsum[cm][bctx] += sur; s->bcnt[cm][bctx]++;
                        if (s->bcnt[cm][bctx] >= 64) { s->bsum[cm][bctx] /= 2; s->bcnt[cm][bctx] = 32; }
                    }
                }
                if (s->mtab) {
                    if (s->mtab[mh]) s->mconf[mh] = (uint8_t)(Dv == mpred ? (s->mconf[mh] < 3 ? s->mconf[mh] + 1 : 3) : 0);
                    s->mval[i] = (int16_t)Dv; s->mtab[mh] = (uint32_t)i + 1;
                }
                if (cm == 0) { gq = q != 0; gsq = iabs(sur); }
            }
        }
    }
}

/* par = {w, h, ch, X, flags, strip_rows} */
static int ps_setup(PS *s, const int *par, const uint8_t *img, const uint8_t *base, const uint8_t *hint, uint8_t *rec) {
    memset(s, 0, sizeof(*s));
    s->w = par[0]; s->h = par[1]; s->ch = par[2]; s->X = par[3]; s->flags = par[4]; s->srows = par[5];
    if (s->srows <= 0 || s->srows > s->h) s->srows = s->h;
    if ((s->flags & F_BLOCKSKIP) && s->srows != s->h && (s->srows % 8)) return -1;
    if (s->ch == 1) s->flags &= ~F_BOND;
    s->step = 2 * s->X + 1; s->img = img; s->base = base; s->hint = hint; s->rec = rec;
    size_t n = (size_t)s->w * s->h * s->ch;
    s->E = (int16_t *)calloc(n, 2); s->sq = (uint16_t *)calloc(n, 2); s->sg = (int8_t *)calloc(n, 1);
    s->perr = (uint16_t *)calloc((size_t)2 * s->w * s->ch * NPRED, 2);
    s->nbx = (s->w + 7) / 8;
    s->bflag = (uint8_t *)calloc((size_t)s->nbx * ((s->h + 7) / 8), 1);
    if (!s->E || !s->sq || !s->sg || !s->perr || !s->bflag) return -1;
    if (s->flags & (F_MATCH | F_MATCH0 | F_MATCHPX)) {
        s->mtab = (uint32_t *)calloc((size_t)1 << MBITS, 4); s->mval = (int16_t *)calloc(n, 2);
        s->mconf = (uint8_t *)calloc((size_t)1 << MBITS, 1);
        if (!s->mtab || !s->mval || !s->mconf) return -1;
    }
    return 0;
}
static void ps_free(PS *s) { free(s->E); free(s->sq); free(s->sg); free(s->perr); free(s->bflag); free(s->qv); free(s->mtab); free(s->mval); free(s->mconf); }

static void ps_clear_rows(PS *s) { memset(s->perr, 0, (size_t)2 * s->w * s->ch * NPRED * 2); }

/* returns total bytes; strip_sizes gets one size per strip; rec gets the picture the receiver will see */
size_t bhp_encode(const uint8_t *img, const uint8_t *base, const uint8_t *hint, const int *par, const uint16_t *init,
                  uint8_t *out, size_t cap, uint32_t *strip_sizes, uint8_t *rec) {
    PS s;
    if (ps_setup(&s, par, img, base, hint, rec)) { ps_free(&s); return 0; }
    const int nstrip = (s.h + s.srows - 1) / s.srows;
    if (s.flags & F_BLOCKSKIP) {
        /* dry run: find which 8x8 blocks need no fix at all */
        s.qv = (int16_t *)calloc((size_t)s.w * s.h * s.ch, 2);
        Cod c; cod_enc(&c, NULL, 0, 1);
        for (int st = 0; st < nstrip; st++) {
            int y0 = st * s.srows, y1 = imin(s.h, y0 + s.srows);
            if (st == 0 || !(s.flags & F_CARRY_STATE)) ps_reset_state(&s, init);
            if (!(s.flags & F_CARRY_ROW)) ps_clear_rows(&s);
            int saved = s.flags; s.flags &= ~F_BLOCKSKIP;
            ps_strip(&s, &c, y0, y1, !(s.flags & F_CARRY_ROW));
            s.flags = saved;
        }
        memset(s.bflag, 0, (size_t)s.nbx * ((s.h + 7) / 8));
        for (int y = 0; y < s.h; y++)
            for (int x = 0; x < s.w; x++)
                for (int k = 0; k < s.ch; k++) if (s.qv[((size_t)y * s.w + x) * s.ch + k]) s.bflag[(y / 8) * s.nbx + x / 8] = 2;
        for (size_t b = 0; b < (size_t)s.nbx * ((s.h + 7) / 8); b++) s.bflag[b] = s.bflag[b] ? 0 : 1;
        memset(s.E, 0, (size_t)s.w * s.h * s.ch * 2); memset(s.sq, 0, (size_t)s.w * s.h * s.ch * 2);
        memset(s.sg, 0, (size_t)s.w * s.h * s.ch);
        free(s.qv); s.qv = NULL;
    }
    size_t total = 0;
    for (int st = 0; st < nstrip; st++) {
        int y0 = st * s.srows, y1 = imin(s.h, y0 + s.srows);
        if (st == 0 || !(s.flags & F_CARRY_STATE)) ps_reset_state(&s, init);
        if (st == 0 || !(s.flags & F_CARRY_ROW)) ps_clear_rows(&s);
        Cod c; cod_enc(&c, out ? out + total : NULL, total < cap ? cap - total : 0, 0);
        ps_strip(&s, &c, y0, y1, !(s.flags & F_CARRY_ROW));
        cod_flush(&c);
        strip_sizes[st] = (uint32_t)c.pos; total += c.pos;
    }
    ps_free(&s);
    return total;
}

/* strip_ok[st] = 0 for a strip that is missing or failed its check. known[] (one per pixel) = 1 if proven.
 * Returns the number of strips that could not be shown. */
int bhp_decode(const uint8_t *in, const uint32_t *strip_sizes, const uint8_t *strip_ok, const uint8_t *base,
               const uint8_t *hint, const int *par, const uint16_t *init, uint8_t *rec, uint8_t *known) {
    PS s;
    if (ps_setup(&s, par, NULL, base, hint, rec)) { ps_free(&s); return -1; }
    const int nstrip = (s.h + s.srows - 1) / s.srows;
    const int linked = (s.flags & (F_CARRY_STATE | F_CARRY_ROW)) != 0, hidden = (s.flags & F_HIDDEN) != 0;
    size_t off = 0; int bad = 0, chain_broken = 0;
    for (int st = 0; st < nstrip; st++) {
        int y0 = st * s.srows, y1 = imin(s.h, y0 + s.srows);
        size_t len = strip_sizes[st];
        int ok = strip_ok ? strip_ok[st] : 1;
        if (linked && chain_broken && !hidden) ok = 0;      /* declared link to a lost strip: can't prove it */
        if (!ok) {
            bad++; chain_broken = 1;
            for (int y = y0; y < y1; y++)
                for (int x = 0; x < s.w; x++) {
                    known[(size_t)y * s.w + x] = 0;
                    for (int k = 0; k < s.ch; k++) {
                        size_t i = ((size_t)y * s.w + x) * s.ch + k;
                        rec[i] = base ? base[i] : 128; s.E[i] = 0; s.sq[i] = 0; s.sg[i] = 0;
                    }
                }
            off += len; continue;
        }
        if (st == 0 || !(s.flags & F_CARRY_STATE)) ps_reset_state(&s, init);
        if (st == 0 || !(s.flags & F_CARRY_ROW)) ps_clear_rows(&s);
        Cod c; cod_dec(&c, in + off, len);
        ps_strip(&s, &c, y0, y1, !(s.flags & F_CARRY_ROW));
        for (int y = y0; y < y1; y++) memset(known + (size_t)y * s.w, 1, s.w);
        off += len;
    }
    ps_free(&s);
    return bad;
}

/* learning snapshot: encode, then hand back the final odds (for building a shared starting table) */
int bhp_final_odds(const uint8_t *img, const uint8_t *base, const int *par, uint16_t *odds_out) {
    PS s; uint8_t *rec = (uint8_t *)malloc((size_t)par[0] * par[1] * par[2]);
    int p2[6]; memcpy(p2, par, sizeof(p2)); p2[4] &= ~F_BLOCKSKIP; p2[5] = 0;
    if (ps_setup(&s, p2, img, base, NULL, rec)) { ps_free(&s); free(rec); return -1; }
    ps_reset_state(&s, NULL); ps_clear_rows(&s);
    Cod c; cod_enc(&c, NULL, 0, 0);   /* real coding (odds learn), output discarded */
    c.cap = 0;
    ps_strip(&s, &c, 0, s.h, 1);
    P2 *p = (P2 *)&s.m; for (size_t i = 0; i < PMODEL_N; i++) { odds_out[2 * i] = p[i].a; odds_out[2 * i + 1] = p[i].b; }
    ps_free(&s); free(rec);
    return (int)PMODEL_N;
}
int bhp_model_size(void) { return (int)PMODEL_N; }

/* ===================== 3. wavelet base coder ===================== */
#define LA (-6497)
#define LB (-217)
#define LG 3616
#define LD 1817
static inline int32_t lift(int32_t c, int32_t a, int32_t b) { return (int32_t)(((int64_t)c * (a + b) + 2048) >> 12); }

static void fwd1(int32_t *x, int n, int st, int32_t *tmp) {
    if (n < 2) return;
    #define X_(i) x[(size_t)(i) * st]
    for (int i = 1; i < n; i += 2) X_(i) += lift(LA, X_(i - 1), i + 1 < n ? X_(i + 1) : X_(i - 1));
    for (int i = 0; i < n; i += 2) X_(i) += lift(LB, i ? X_(i - 1) : X_(i + 1), i + 1 < n ? X_(i + 1) : X_(i - 1));
    for (int i = 1; i < n; i += 2) X_(i) += lift(LG, X_(i - 1), i + 1 < n ? X_(i + 1) : X_(i - 1));
    for (int i = 0; i < n; i += 2) X_(i) += lift(LD, i ? X_(i - 1) : X_(i + 1), i + 1 < n ? X_(i + 1) : X_(i - 1));
    int nl = (n + 1) / 2;
    for (int i = 0; i < n; i++) tmp[(i & 1) ? nl + i / 2 : i / 2] = X_(i);
    for (int i = 0; i < n; i++) X_(i) = tmp[i];
    #undef X_
}
static void inv1(int32_t *x, int n, int st, int32_t *tmp) {
    if (n < 2) return;
    #define X_(i) x[(size_t)(i) * st]
    int nl = (n + 1) / 2;
    for (int i = 0; i < n; i++) tmp[i] = X_((i & 1) ? nl + i / 2 : i / 2);
    for (int i = 0; i < n; i++) X_(i) = tmp[i];
    for (int i = 0; i < n; i += 2) X_(i) -= lift(LD, i ? X_(i - 1) : X_(i + 1), i + 1 < n ? X_(i + 1) : X_(i - 1));
    for (int i = 1; i < n; i += 2) X_(i) -= lift(LG, X_(i - 1), i + 1 < n ? X_(i + 1) : X_(i - 1));
    for (int i = 0; i < n; i += 2) X_(i) -= lift(LB, i ? X_(i - 1) : X_(i + 1), i + 1 < n ? X_(i + 1) : X_(i - 1));
    for (int i = 1; i < n; i += 2) X_(i) -= lift(LA, X_(i - 1), i + 1 < n ? X_(i + 1) : X_(i - 1));
    #undef X_
}
static void dwt2(int32_t *p, int w, int h, int levels, int inverse) {
    int32_t *tmp = (int32_t *)malloc(sizeof(int32_t) * (size_t)(w > h ? w : h));
    int ws[16], hs[16]; ws[0] = w; hs[0] = h;
    for (int l = 1; l <= levels; l++) { ws[l] = (ws[l - 1] + 1) / 2; hs[l] = (hs[l - 1] + 1) / 2; }
    if (!inverse) {
        for (int l = 0; l < levels; l++) {
            for (int y = 0; y < hs[l]; y++) fwd1(p + (size_t)y * w, ws[l], 1, tmp);
            for (int x = 0; x < ws[l]; x++) fwd1(p + x, hs[l], w, tmp);
        }
    } else {
        for (int l = levels - 1; l >= 0; l--) {
            for (int x = 0; x < ws[l]; x++) inv1(p + x, hs[l], w, tmp);
            for (int y = 0; y < hs[l]; y++) inv1(p + (size_t)y * w, ws[l], 1, tmp);
        }
    }
    free(tmp);
}

#define WNZ 16
#define WNM 6
#define WNG 6
typedef struct {
    P2 z[WNG][WNZ];
    P2 mu[WNG][WNM][15];
    P2 eu[WNG][NK]; P2 em[WNG][NK * NK];
    P2 sg[WNG][3][9];
    P2 llz[3][8]; P2 llu[3][NK]; P2 llm[3][NK * NK]; P2 lls[3];
} WModel;
static const int WZ_T[WNZ - 1] = {0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 90};

/* steps: per channel class (0 luma, 1 chroma), [0] = LL, then for level L (1 = finest) orientation o (0 HL,1 LH,2 HH):
 * steps[cc * (1 + 3*levels) + 1 + (L-1)*3 + o]. theta (encoder only) and rho in 1/256 of a step. */
typedef struct {
    int w, h, ch, levels; const int *steps; int theta, rho;
    int ws[16], hs[16];
} WP;

static inline int wq(int32_t c, int step, int theta) {
    int64_t a = c < 0 ? -(int64_t)c : c;
    int q = (int)((a * 256 + (int64_t)theta * step) / ((int64_t)256 * step));
    return c < 0 ? -q : q;
}
static inline int32_t wdq(int q, int step, int rho) {
    if (!q) return 0;
    int64_t a = (int64_t)(q < 0 ? -q : q) * 256 + rho;
    int32_t v = (int32_t)((a * step + 128) >> 8);
    return q < 0 ? -v : v;
}

/* LL band of one channel: guess from neighbours, send the miss */
static void w_code_ll(Cod *c, WModel *m, const WP *P, int32_t *qp, int cc) {
    const int w = P->w, L = P->levels;
    int lw = P->ws[L], lh = P->hs[L];
    for (int y = 0; y < lh; y++)
        for (int x = 0; x < lw; x++) {
            int A = x ? qp[(size_t)y * w + x - 1] : (y ? qp[(size_t)(y - 1) * w + x] : 0);
            int B = y ? qp[(size_t)(y - 1) * w + x] : A;
            int C = (x && y) ? qp[(size_t)(y - 1) * w + x - 1] : B;
            int pred = med3(A, B, C);
            int act = iabs(A - C) + iabs(B - C); int ac = act == 0 ? 0 : act < 2 ? 1 : act < 4 ? 2 : act < 8 ? 3 : act < 16 ? 4 : act < 32 ? 5 : act < 64 ? 6 : 7;
            int r = c->mode != 1 ? qp[(size_t)y * w + x] - pred : 0;
            int nz = cbit(c, &m->llz[cc][ac], r != 0);
            if (nz) {
                unsigned u = c_uint(c, m->llu[cc], NK, m->llm[cc], (unsigned)(iabs(r) - 1)) + 1;
                int neg = cbit(c, &m->lls[cc], r < 0);
                r = neg ? -(int)u : (int)u;
            } else r = 0;
            qp[(size_t)y * w + x] = pred + r;
        }
}
/* the three detail bands of one level of one channel. lum = luma plane's q (for chroma contexts) or NULL */
static void w_code_lev(Cod *c, WModel *m, const WP *P, int32_t *qp, const int32_t *lum, int cc, int lev) {
    const int w = P->w, L = P->levels;
    {
        int bw = P->ws[lev], bh = P->hs[lev];        /* size of this level's low band */
        int fw = P->ws[lev - 1], fh = P->hs[lev - 1]; /* full region at this level */
        int g = (lev == 1 ? 0 : lev == 2 ? 1 : 2) + (cc ? 3 : 0);
        for (int o = 0; o < 3; o++) {
            int x0 = (o == 0 || o == 2) ? bw : 0, y0 = (o == 1 || o == 2) ? bh : 0;
            int x1 = (o == 0 || o == 2) ? fw : bw, y1 = (o == 1 || o == 2) ? fh : bh;
            int px0 = 0, py0 = 0, pw = 0, ph = 0;    /* parent band (same orientation, one level coarser) */
            if (lev < L) {
                int pbw = P->ws[lev + 1], pbh = P->hs[lev + 1], pfw = P->ws[lev], pfh = P->hs[lev];
                px0 = (o == 0 || o == 2) ? pbw : 0; py0 = (o == 1 || o == 2) ? pbh : 0;
                pw = ((o == 0 || o == 2) ? pfw : pbw) - px0; ph = ((o == 1 || o == 2) ? pfh : pbh) - py0;
            }
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++) {
                    #define QA(xx, yy) qp[(size_t)(yy) * w + (xx)]
                    int l = x > x0 ? iabs(QA(x - 1, y)) : 0;
                    int ll = x > x0 + 1 ? iabs(QA(x - 2, y)) : 0;
                    int u = y > y0 ? iabs(QA(x, y - 1)) : 0;
                    int uu = y > y0 + 1 ? iabs(QA(x, y - 2)) : 0;
                    int ul = (x > x0 && y > y0) ? iabs(QA(x - 1, y - 1)) : 0;
                    int ur = (x + 1 < x1 && y > y0) ? iabs(QA(x + 1, y - 1)) : 0;
                    int pa = 0;
                    if (pw > 0) {
                        int bx = (x - x0) / 2, by = (y - y0) / 2;
                        if (bx < pw && by < ph) pa = iabs(QA(px0 + bx, py0 + by));
                    }
                    int lu = lum ? iabs(lum[(size_t)y * w + x]) : 0;
                    int sl = x > x0 ? (QA(x - 1, y) > 0) - (QA(x - 1, y) < 0) : 0;
                    int su = y > y0 ? (QA(x, y - 1) > 0) - (QA(x, y - 1) < 0) : 0;
                    #undef QA
                    int e = 2 * imin(l, 16) + 2 * imin(u, 16) + imin(ul, 16) + imin(ur, 16) + imin(ll, 8) + imin(uu, 8) +
                            2 * imin(pa, 16) + 2 * imin(lu, 16);
                    int zc = WNZ - 1; for (int i = 0; i < WNZ - 1; i++) if (e <= WZ_T[i]) { zc = i; break; }
                    int mc = e <= 2 ? 0 : e <= 5 ? 1 : e <= 10 ? 2 : e <= 20 ? 3 : e <= 40 ? 4 : 5;
                    int32_t *qq = &qp[(size_t)y * w + x];
                    int q = c->mode != 1 ? *qq : 0;
                    int nz = cbit(c, &m->z[g][zc], q != 0);
                    if (!nz) { *qq = 0; continue; }
                    unsigned a = c->mode != 1 ? (unsigned)(iabs(q) - 1) : 0, v = 0;
                    /* unary up to 14, then escape */
                    int i;
                    for (i = 0; i < 14; i++) {
                        int more = cbit(c, &m->mu[g][mc][i], c->mode != 1 ? (a > (unsigned)i) : 0);
                        if (!more) break;
                    }
                    if (i < 14) v = (unsigned)i;
                    else v = 14 + c_uint(c, m->eu[g], NK, m->em[g], c->mode != 1 ? a - 14 : 0);
                    int neg = cbit(c, &m->sg[g][o][(sl + 1) * 3 + (su + 1)], q < 0);
                    *qq = neg ? -(int)(v + 1) : (int)(v + 1);
                }
        }
    }
}
/* codes one channel's quantized plane qp (Mallat layout): LL, then detail bands coarse to fine */
static void w_code_plane(Cod *c, WModel *m, const WP *P, int32_t *qp, const int32_t *lum, int cc) {
    w_code_ll(c, m, P, qp, cc);
    for (int lev = P->levels; lev >= 1; lev--) w_code_lev(c, m, P, qp, lum, cc, lev);
}

static void w_setup(WP *P, int w, int h, int ch, int levels, const int *steps, int theta, int rho) {
    P->w = w; P->h = h; P->ch = ch; P->levels = levels; P->steps = steps; P->theta = theta; P->rho = rho;
    P->ws[0] = w; P->hs[0] = h;
    for (int l = 1; l <= levels; l++) { P->ws[l] = (P->ws[l - 1] + 1) / 2; P->hs[l] = (P->hs[l - 1] + 1) / 2; }
}
static int band_step(const WP *P, int cc, int x, int y) {
    const int *st = P->steps + cc * (1 + 3 * P->levels);
    for (int lev = 1; lev <= P->levels; lev++) {
        int bw = P->ws[lev], bh = P->hs[lev];
        if (x >= bw || y >= bh) { int o = (x >= bw && y >= bh) ? 2 : (x >= bw ? 0 : 1); return st[1 + (lev - 1) * 3 + o]; }
    }
    return st[0];
}
/* colour: integer YCoCg-R; planes carry 2 extra bits of precision */
static void to_planes(const uint8_t *img, int w, int h, int ch, int32_t **pl) {
    size_t n = (size_t)w * h;
    for (size_t i = 0; i < n; i++) {
        if (ch == 1) { pl[0][i] = (int32_t)img[i] * 4 - 512; continue; }
        int R = img[3 * i], G = img[3 * i + 1], Bc = img[3 * i + 2];
        int Co = R - Bc, t = Bc + (Co >> 1), Cg = G - t, Y = t + (Cg >> 1);
        pl[0][i] = Y * 4 - 512; pl[1][i] = Co * 4; pl[2][i] = Cg * 4;
    }
}
static inline int rnd4(int32_t v) { return (int)((v + 2) >> 2); }
static void from_planes(int32_t **pl, int w, int h, int ch, uint8_t *img) {
    size_t n = (size_t)w * h;
    for (size_t i = 0; i < n; i++) {
        if (ch == 1) { img[i] = (uint8_t)clamp255(rnd4(pl[0][i] + 512)); continue; }
        int Y = rnd4(pl[0][i] + 512), Co = rnd4(pl[1][i]), Cg = rnd4(pl[2][i]);
        int t = Y - (Cg >> 1), G = Cg + t, Bc = t - (Co >> 1), R = Bc + Co;
        img[3 * i] = (uint8_t)clamp255(R); img[3 * i + 1] = (uint8_t)clamp255(G); img[3 * i + 2] = (uint8_t)clamp255(Bc);
    }
}
static size_t w_run(Cod *c, const uint8_t *img, int w, int h, int ch, int levels, const int *steps, int theta, int rho,
                    uint8_t *rec) {
    WP P; w_setup(&P, w, h, ch, levels, steps, theta, rho);
    size_t n = (size_t)w * h;
    int32_t *pl[3] = {0, 0, 0};
    for (int k = 0; k < ch; k++) pl[k] = (int32_t *)calloc(n, sizeof(int32_t));
    WModel *m = (WModel *)malloc(sizeof(WModel)); p2_fill((P2 *)m, sizeof(WModel) / sizeof(P2));
    if (c->mode != 1) {
        to_planes(img, w, h, ch, pl);
        for (int k = 0; k < ch; k++) {
            dwt2(pl[k], w, h, levels, 0);
            int cc = k ? 1 : 0;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    int st = band_step(&P, cc, x, y);
                    int lowband = x < P.ws[levels] && y < P.hs[levels];
                    pl[k][(size_t)y * w + x] = wq(pl[k][(size_t)y * w + x], st, lowband ? 128 : theta);
                }
        }
    }
    for (int k = 0; k < ch; k++) w_code_plane(c, m, &P, pl[k], k ? pl[0] : NULL, k ? 1 : 0);
    for (int k = 0; k < ch; k++) {
        int cc = k ? 1 : 0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                int st = band_step(&P, cc, x, y);
                int lowband = x < P.ws[levels] && y < P.hs[levels];
                pl[k][(size_t)y * w + x] = wdq(pl[k][(size_t)y * w + x], st, lowband ? 0 : rho);
            }
    }
    for (int k = 0; k < ch; k++) dwt2(pl[k], w, h, levels, 1);
    from_planes(pl, w, h, ch, rec);
    for (int k = 0; k < ch; k++) free(pl[k]);
    free(m);
    return c->pos;
}
/* SURVIVAL DIAL FOR THE BASE (Oct 21 evening): the same picture, coded as levels+1 separate streams (groups):
 * group 0 = the LL band of every channel, group g = level (levels-g+1) of every channel (coarse to fine). The learning
 * odds carry on from group to group, so group g can only be read if groups 0..g-1 were. Decoding the first ngood
 * groups and leaving the rest at zero gives a blurry-but-true picture; the encoder measures how far it can be off. */
static void w_run_split(Cod *cs, int ngood, const uint8_t *img, int w, int h, int ch, int levels, const int *steps,
                        int theta, int rho, uint8_t *rec) {
    WP P; w_setup(&P, w, h, ch, levels, steps, theta, rho);
    size_t n = (size_t)w * h;
    int32_t *pl[3] = {0, 0, 0};
    for (int k = 0; k < ch; k++) pl[k] = (int32_t *)calloc(n, sizeof(int32_t));
    WModel *m = (WModel *)malloc(sizeof(WModel)); p2_fill((P2 *)m, sizeof(WModel) / sizeof(P2));
    const int enc = cs[0].mode != 1;
    if (enc) {
        to_planes(img, w, h, ch, pl);
        for (int k = 0; k < ch; k++) {
            dwt2(pl[k], w, h, levels, 0);
            int cc = k ? 1 : 0;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    int st = band_step(&P, cc, x, y);
                    int lowband = x < P.ws[levels] && y < P.hs[levels];
                    pl[k][(size_t)y * w + x] = wq(pl[k][(size_t)y * w + x], st, lowband ? 128 : theta);
                }
        }
    }
    for (int g = 0; g <= levels; g++) {
        if (g >= ngood) {           /* decoder: this group (and every finer one) is missing: those values stay 0 */
            if (!enc) for (int k = 0; k < ch; k++) {
                int lev = levels - g + 1;
                if (g == 0) { for (int y = 0; y < P.hs[levels]; y++) for (int x = 0; x < P.ws[levels]; x++) pl[k][(size_t)y * w + x] = 0; }
                else {
                    int bw = P.ws[lev], bh = P.hs[lev], fw = P.ws[lev - 1], fh = P.hs[lev - 1];
                    for (int y = 0; y < fh; y++) for (int x = 0; x < fw; x++) if (x >= bw || y >= bh) pl[k][(size_t)y * w + x] = 0;
                }
            }
            continue;
        }
        for (int k = 0; k < ch; k++) {
            if (g == 0) w_code_ll(&cs[g], m, &P, pl[k], k ? 1 : 0);
            else w_code_lev(&cs[g], m, &P, pl[k], k ? pl[0] : NULL, k ? 1 : 0, levels - g + 1);
        }
    }
    for (int k = 0; k < ch; k++) {
        int cc = k ? 1 : 0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                int st = band_step(&P, cc, x, y);
                int lowband = x < P.ws[levels] && y < P.hs[levels];
                pl[k][(size_t)y * w + x] = wdq(pl[k][(size_t)y * w + x], st, lowband ? 0 : rho);
            }
    }
    for (int k = 0; k < ch; k++) dwt2(pl[k], w, h, levels, 1);
    from_planes(pl, w, h, ch, rec);
    for (int k = 0; k < ch; k++) free(pl[k]);
    free(m);
}
/* sizes: levels+1 group sizes out. Returns total bytes. */
size_t bhw_encode_split(const uint8_t *img, int w, int h, int ch, int levels, const int *steps, int theta, int rho,
                        uint8_t *out, size_t cap, uint32_t *sizes, uint8_t *rec) {
    Cod cs[17];
    /* each group gets its own region of the output; packed afterwards */
    size_t part = cap / (size_t)(levels + 1);
    for (int g = 0; g <= levels; g++) cod_enc(&cs[g], out + (size_t)g * part, part, 0);
    w_run_split(cs, levels + 1, img, w, h, ch, levels, steps, theta, rho, rec);
    size_t total = 0;
    for (int g = 0; g <= levels; g++) {
        cod_flush(&cs[g]);
        if (cs[g].pos > part) return 0;      /* caller gives a bigger buffer */
        sizes[g] = (uint32_t)cs[g].pos;
        memmove(out + total, out + (size_t)g * part, cs[g].pos);
        total += cs[g].pos;
    }
    return total;
}
/* decodes the first ngood groups (sizes as written); the rest count as lost */
int bhw_decode_split(const uint8_t *in, const uint32_t *sizes, int ngood, int w, int h, int ch, int levels,
                     const int *steps, int rho, uint8_t *rec) {
    Cod cs[17]; size_t off = 0;
    for (int g = 0; g <= levels; g++) {
        cod_dec(&cs[g], g < ngood ? in + off : in, g < ngood ? sizes[g] : 0);
        if (g < ngood) off += sizes[g];
    }
    w_run_split(cs, ngood, NULL, w, h, ch, levels, steps, 0, rho, rec);
    return 0;
}
size_t bhw_encode(const uint8_t *img, int w, int h, int ch, int levels, const int *steps, int theta, int rho,
                  uint8_t *out, size_t cap, uint8_t *rec) {
    Cod c; cod_enc(&c, out, cap, 0);
    w_run(&c, img, w, h, ch, levels, steps, theta, rho, rec);
    cod_flush(&c);
    return c.pos;
}
int bhw_decode(const uint8_t *in, size_t len, int w, int h, int ch, int levels, const int *steps, int rho, uint8_t *rec) {
    Cod c; cod_dec(&c, in, len);
    w_run(&c, NULL, w, h, ch, levels, steps, 0, rho, rec);
    return 0;
}
/* plain transform access for tests (float-free): forward or inverse on one int32 plane */
void bhw_dwt(int32_t *p, int w, int h, int levels, int inverse) { dwt2(p, w, h, levels, inverse); }

/* ===================== 4. small helpers: integer maps, motion ===================== */
/* code n signed ints; mode 1 = 2-D map of width w (contexts from left and up) */
typedef struct { P2 z[9]; P2 ue[9][NK]; P2 um[NK * NK]; P2 s[3]; } IModel;
static void int_run(Cod *c, int32_t *v, int n, int w) {
    IModel *m = (IModel *)malloc(sizeof(IModel)); p2_fill((P2 *)m, sizeof(IModel) / sizeof(P2));
    for (int i = 0; i < n; i++) {
        int l = 0, u = 0;
        if (w > 0) { if (i % w) l = iabs(v[i - 1]); if (i >= w) u = iabs(v[i - w]); }
        else if (i) l = iabs(v[i - 1]);
        int cx = (l == 0 ? 0 : l < 3 ? 1 : 2) * 3 + (u == 0 ? 0 : u < 3 ? 1 : 2);
        int q = c->mode != 1 ? v[i] : 0;
        int nz = cbit(c, &m->z[cx], q != 0);
        if (nz) {
            unsigned a = c_uint(c, m->ue[cx], NK, m->um, (unsigned)(iabs(q) - 1)) + 1;
            int sgc = (w > 0 && i % w) ? ((v[i - 1] > 0) - (v[i - 1] < 0) + 1) : 1;
            int neg = cbit(c, &m->s[sgc], q < 0);
            q = neg ? -(int)a : (int)a;
        } else q = 0;
        v[i] = q;
    }
    free(m);
}
size_t bhint_encode(const int32_t *v, int n, int w, uint8_t *out, size_t cap) {
    int32_t *t = (int32_t *)malloc(sizeof(int32_t) * (size_t)(n ? n : 1)); memcpy(t, v, sizeof(int32_t) * (size_t)n);
    Cod c; cod_enc(&c, out, cap, 0); int_run(&c, t, n, w); cod_flush(&c); free(t); return c.pos;
}
int bhint_decode(const uint8_t *in, size_t len, int n, int w, int32_t *v) {
    Cod c; cod_dec(&c, in, len); int_run(&c, v, n, w); return 0;
}

/* half-pixel sample of plane p (w x h) at (2x+mx, 2y+my) in half-pel units, edges repeat */
static inline int hp(const uint8_t *p, int w, int h, int X2, int Y2) {
    int x = X2 >> 1, y = Y2 >> 1, fx = X2 & 1, fy = Y2 & 1;
    #define PX(xx, yy) p[(size_t)imin(imax(yy, 0), h - 1) * w + imin(imax(xx, 0), w - 1)]
    if (!fx && !fy) return PX(x, y);
    if (fx && !fy) return (PX(x, y) + PX(x + 1, y) + 1) >> 1;
    if (!fx && fy) return (PX(x, y) + PX(x, y + 1) + 1) >> 1;
    return (PX(x, y) + PX(x + 1, y) + PX(x, y + 1) + PX(x + 1, y + 1) + 2) >> 2;
    #undef PX
}
/* motion copy: out = ref moved by one vector per bs x bs block (vectors in half pixels; mv[2*b] = x, mv[2*b+1] = y) */
void bh_mc(const uint8_t *ref, int w, int h, int bs, const int32_t *mv, uint8_t *out) {
    int nbx = (w + bs - 1) / bs;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int b = (y / bs) * nbx + x / bs;
            out[(size_t)y * w + x] = (uint8_t)hp(ref, w, h, 2 * x + mv[2 * b], 2 * y + mv[2 * b + 1]);
        }
}
static int64_t blk_sad(const uint8_t *cur, const uint8_t *ref, int w, int h, int bx0, int by0, int bs, int mx, int my, int64_t stop) {
    int64_t s = 0;
    for (int y = by0; y < imin(h, by0 + bs); y++) {
        for (int x = bx0; x < imin(w, bx0 + bs); x++) s += iabs(cur[(size_t)y * w + x] - hp(ref, w, h, 2 * x + mx, 2 * y + my));
        if (s >= stop) return s;
    }
    return s;
}
/* motion search on one plane: for every block, the vector (half pixels) that best copies ref onto cur */
void bh_me(const uint8_t *cur, const uint8_t *ref, int w, int h, int bs, int range, int lambda, int32_t *mv) {
    int nbx = (w + bs - 1) / bs, nby = (h + bs - 1) / bs;
    for (int by = 0; by < nby; by++)
        for (int bx = 0; bx < nbx; bx++) {
            int b = by * nbx + bx;
            int pmx = 0, pmy = 0;
            if (bx && by) {
                int ax = mv[2 * (b - 1)], ay = mv[2 * (b - 1) + 1], ux = mv[2 * (b - nbx)], uy = mv[2 * (b - nbx) + 1];
                int rx = bx + 1 < nbx ? mv[2 * (b - nbx + 1)] : ux, ry = bx + 1 < nbx ? mv[2 * (b - nbx + 1) + 1] : uy;
                { int a = ax, bb = ux, cc = rx; pmx = a > bb ? (bb > cc ? bb : (a > cc ? cc : a)) : (a > cc ? a : (bb > cc ? cc : bb)); }
                { int a = ay, bb = uy, cc = ry; pmy = a > bb ? (bb > cc ? bb : (a > cc ? cc : a)) : (a > cc ? a : (bb > cc ? cc : bb)); }
            } else if (bx) { pmx = mv[2 * (b - 1)]; pmy = mv[2 * (b - 1) + 1]; }
            else if (by) { pmx = mv[2 * (b - nbx)]; pmy = mv[2 * (b - nbx) + 1]; }
            int bxp = bx * bs, byp = by * bs;
            int64_t best = INT64_MAX; int bmx = 0, bmy = 0;
            #define TRY(MX, MY) { int64_t cst = (int64_t)lambda * (iabs((MX) - pmx) + iabs((MY) - pmy)); \
                int64_t sd = blk_sad(cur, ref, w, h, bxp, byp, bs, (MX), (MY), best - cst); \
                if (sd + cst < best) { best = sd + cst; bmx = (MX); bmy = (MY); } }
            TRY(0, 0);
            TRY(pmx & ~1, pmy & ~1);
            /* coarse full search (2 px steps), then 1 px, then half px */
            int cx = 0, cy = 0;
            for (int my = -range; my <= range; my += 2)
                for (int mx = -range; mx <= range; mx += 2) TRY(2 * mx, 2 * my);
            cx = bmx; cy = bmy;
            for (int dy = -2; dy <= 2; dy += 2) for (int dx = -2; dx <= 2; dx += 2) TRY(cx + dx, cy + dy);
            cx = bmx; cy = bmy;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) TRY(cx + dx, cy + dy);
            #undef TRY
            mv[2 * b] = bmx; mv[2 * b + 1] = bmy;
        }
}
