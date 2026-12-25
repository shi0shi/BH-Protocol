/*
 * bht.c - BHT (Black Hole Text) in C. Same rules and same coder as bht_logs.py, byte for byte:
 * template library + near match, column memory for numbers, word memory, adaptive arithmetic coder.
 * Every log line is its own message (stream mode); sender and receiver keep the same memory.
 *
 * Test: the 4 Loghub logs (2,000 lines each).
 *   1. sizes must equal the Python results (proves the C version is the same coder)
 *   2. every message decodes back to exactly the original line
 *   3. speed vs zstd 1.6.0 in streaming mode (one context, flushed after every line), level 19 and 3
 *
 * Build: cc -O2 -o bht bht.c -I../zstd_build/src/lib ../zstd_build/src/lib/libzstd.so
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zstd.h>

#define HALF (1ULL << 31)
#define QUARTER (1ULL << 30)
#define TOPV ((1ULL << 32) - 1)
#define MARK 1

static void *xmalloc(size_t n) { void *p = calloc(1, n ? n : 1); if (!p) { perror("calloc"); exit(1); } return p; }

/* ------------------------------------------------------------------ model + coder */
typedef struct { int n; uint32_t *f; uint32_t total; } Model;

static Model *model_new(int n) {
    Model *m = xmalloc(sizeof *m);
    m->n = n; m->f = xmalloc(n * sizeof(uint32_t)); m->total = n;
    for (int i = 0; i < n; i++) m->f[i] = 1;
    return m;
}
static void model_update(Model *m, int s) {
    m->f[s] += 24; m->total += 24;
    if (m->total > (1u << 16)) {
        uint32_t t = 0;
        for (int i = 0; i < m->n; i++) { m->f[i] = (m->f[i] + 1) / 2; t += m->f[i]; }
        m->total = t;
    }
}

typedef struct {
    uint64_t low, high; int64_t code; long pending; int dec;
    uint8_t *buf; size_t nbits, cap;            /* encoder output */
    const uint8_t *in; size_t inbits, pos;      /* decoder input */
} Coder;

static void putbit(Coder *c, int b) {
    if (c->nbits == c->cap * 8) {
        size_t nc = c->cap ? c->cap * 2 : 64;
        c->buf = realloc(c->buf, nc); memset(c->buf + c->cap, 0, nc - c->cap); c->cap = nc;
    }
    if (b) c->buf[c->nbits >> 3] |= 0x80 >> (c->nbits & 7);
    c->nbits++;
}
static void emit(Coder *c, int b) { putbit(c, b); for (; c->pending > 0; c->pending--) putbit(c, 1 - b); }
static int getbit(Coder *c) {
    int b = c->pos < c->inbits ? (c->in[c->pos >> 3] >> (7 - (c->pos & 7))) & 1 : 0;
    c->pos++; return b;
}
static void coder_enc(Coder *c) { memset(c->buf ? c->buf : (uint8_t *)c, 0, 0); c->low = 0; c->high = TOPV; c->pending = 0; c->dec = 0; c->nbits = 0; if (c->buf) memset(c->buf, 0, c->cap); c->code = 0; }
static void coder_dec(Coder *c, const uint8_t *in, size_t n) {
    c->low = 0; c->high = TOPV; c->pending = 0; c->dec = 1; c->in = in; c->inbits = n * 8; c->pos = 0; c->code = 0;
    for (int i = 0; i < 32; i++) c->code = (c->code << 1) | getbit(c);
}
static void narrow(Coder *c, uint64_t lo, uint64_t hi, uint64_t total) {
    uint64_t rng = c->high - c->low + 1;
    c->high = c->low + rng * hi / total - 1;
    c->low = c->low + rng * lo / total;
    for (;;) {
        if (c->high < HALF) { if (!c->dec) emit(c, 0); }
        else if (c->low >= HALF) { if (!c->dec) emit(c, 1); c->low -= HALF; c->high -= HALF; c->code -= HALF; }
        else if (c->low >= QUARTER && c->high < HALF + QUARTER) {
            if (!c->dec) c->pending++;
            c->low -= QUARTER; c->high -= QUARTER; c->code -= QUARTER;
        } else break;
        c->low <<= 1; c->high = (c->high << 1) | 1;
        if (c->dec) c->code = (c->code << 1) | getbit(c);
    }
}
static int symbol(Coder *c, Model *m, int s) {
    uint64_t lo = 0;
    if (c->dec) {
        uint64_t rng = c->high - c->low + 1;
        uint64_t v = ((uint64_t)(c->code - (int64_t)c->low) + 1) * m->total - 1;
        v /= rng;
        for (s = 0; s < m->n - 1 && lo + m->f[s] <= v; s++) lo += m->f[s];
    } else {
        for (int i = 0; i < s; i++) lo += m->f[i];
    }
    narrow(c, lo, lo + m->f[s], m->total);
    model_update(m, s);
    return s;
}
static uint64_t uniform(Coder *c, uint64_t n, uint64_t v) {
    if (c->dec) {
        uint64_t rng = c->high - c->low + 1;
        v = (((uint64_t)(c->code - (int64_t)c->low) + 1) * n - 1) / rng;
    }
    narrow(c, v, v + 1, n);
    return v;
}
static int64_t integer(Coder *c, Model *m, int64_t v) {
    int64_t z = v >= 0 ? 2 * v : -2 * v - 1, esc = m->n - 1;
    int64_t s = symbol(c, m, c->dec ? 0 : (int)(z < esc ? z : esc));
    z = s == esc ? esc + (int64_t)uniform(c, 4096, c->dec ? 0 : (uint64_t)(z - esc)) : s;
    return z % 2 == 0 ? z / 2 : -(z + 1) / 2;
}
static size_t coder_finish(Coder *c) { c->pending++; emit(c, c->low < QUARTER ? 0 : 1); return (c->nbits + 7) / 8; }

/* ------------------------------------------------------------------ strings and maps */
typedef struct { char *s; int len; } Str;
static Str *strs; static int nstr, capstr; static int *stab; static size_t stabsz;

static uint64_t fnv(const char *s, int n) { uint64_t h = 1469598103934665603ULL; for (int i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 1099511628211ULL; } return h; }
static int intern(const char *s, int len) {
    if (!stab || (size_t)nstr * 2 >= stabsz) {
        size_t ns = stabsz ? stabsz * 2 : 1 << 12; int *t = xmalloc(ns * sizeof(int));
        for (size_t i = 0; i < ns; i++) t[i] = -1;
        for (int id = 0; id < nstr; id++) { size_t h = fnv(strs[id].s, strs[id].len) & (ns - 1); while (t[h] >= 0) h = (h + 1) & (ns - 1); t[h] = id; }
        free(stab); stab = t; stabsz = ns;
    }
    size_t h = fnv(s, len) & (stabsz - 1);
    while (stab[h] >= 0) {
        Str *x = &strs[stab[h]];
        if (x->len == len && !memcmp(x->s, s, len)) return stab[h];
        h = (h + 1) & (stabsz - 1);
    }
    if (nstr == capstr) { capstr = capstr ? capstr * 2 : 1024; strs = realloc(strs, capstr * sizeof(Str)); }
    strs[nstr].s = xmalloc(len + 1); memcpy(strs[nstr].s, s, len); strs[nstr].len = len;
    stab[h] = nstr;
    return nstr++;
}

typedef struct { uint64_t *k; void **v; size_t n, cap; } HMap;
static void **hget(HMap *m, uint64_t key) {          /* returns the slot for key (creates it empty) */
    if (m->n * 2 >= m->cap) {
        size_t nc = m->cap ? m->cap * 2 : 256; uint64_t *k = xmalloc(nc * 8); void **v = xmalloc(nc * sizeof(void *));
        for (size_t i = 0; i < m->cap; i++) if (m->v[i]) { size_t h = (m->k[i] * 0x9E3779B97F4A7C15ULL) >> 20 & (nc - 1); while (v[h]) h = (h + 1) & (nc - 1); k[h] = m->k[i]; v[h] = m->v[i]; }
        free(m->k); free(m->v); m->k = k; m->v = v; m->cap = nc;
    }
    size_t h = (key * 0x9E3779B97F4A7C15ULL) >> 20 & (m->cap - 1);
    while (m->v[h] && m->k[h] != key) h = (h + 1) & (m->cap - 1);
    if (!m->v[h]) { m->k[h] = key; m->n++; }
    return &m->v[h];
}

typedef struct { int *a; int n, cap; } IVec;
static void ipush(IVec *v, int x) { if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 8; v->a = realloc(v->a, v->cap * sizeof(int)); } v->a[v->n++] = x; }
static void ifront(int *a, int *n, int cap, int pos, int x) { /* move-to-front: remove a[pos] (if pos>=0), put x first, cap length */
    if (pos >= 0) memmove(a + 1, a, pos * sizeof(int));
    else { int m = *n < cap ? *n : cap - 1; memmove(a + 1, a, m * sizeof(int)); if (*n < cap) (*n)++; }
    a[0] = x;
}

/* ------------------------------------------------------------------ BHT state */
typedef struct { uint64_t mru[8]; int nm; Model *mode, *pad, *lenm; } Field;
typedef struct { int mru[16]; int nm; Model *m; } Word;
typedef struct { int *ids; int n; } Tmpl;

typedef struct {
    Tmpl *tm; int ntm, captm;
    IVec mtf, buckets[4096];
    Model **mt; int capmt;
    int prev_t;
    HMap fields, words;
    int smru[256], nsmru;
    Model *m_str, *m_slen, *m_byte[256], *m_ntok, *m_nover, *m_delta, *m_digits;
} BHT;

static BHT *bht_new(void) {
    BHT *s = xmalloc(sizeof *s);
    s->prev_t = -1;
    s->m_str = model_new(257); s->m_slen = model_new(64); s->m_ntok = model_new(64);
    s->m_nover = model_new(3); s->m_delta = model_new(64); s->m_digits = model_new(32);
    return s;
}
static Model *tmodel(BHT *s, int prev) {
    int i = prev + 1;
    if (i >= s->capmt) { int nc = s->capmt ? s->capmt * 2 : 256; while (nc <= i) nc *= 2; s->mt = realloc(s->mt, nc * sizeof(Model *)); memset(s->mt + s->capmt, 0, (nc - s->capmt) * sizeof(Model *)); s->capmt = nc; }
    if (!s->mt[i]) s->mt[i] = model_new(64);
    return s->mt[i];
}
static int find(const int *a, int n, int x) { for (int i = 0; i < n; i++) if (a[i] == x) return i; return -1; }

static int literal(Coder *c, BHT *s, int sid) {
    char buf[4096];
    int n = (int)integer(c, s->m_slen, c->dec ? 0 : strs[sid].len), prev = 0;
    for (int i = 0; i < n; i++) {
        if (!s->m_byte[prev]) s->m_byte[prev] = model_new(256);
        int x = symbol(c, s->m_byte[prev], c->dec ? 0 : (uint8_t)strs[sid].s[i]);
        buf[i] = (char)x; prev = x;
    }
    return c->dec ? intern(buf, n) : sid;
}
static int string(Coder *c, BHT *s, int sid) {
    int idx = c->dec ? 0 : find(s->smru, s->nsmru, sid);
    int sym = symbol(c, s->m_str, c->dec ? 0 : (idx < 0 ? 256 : idx));
    sid = sym < 256 ? s->smru[sym] : literal(c, s, sid);
    ifront(s->smru, &s->nsmru, 256, find(s->smru, s->nsmru, sid), sid);
    return sid;
}
static int slot_word(Coder *c, BHT *s, uint64_t key, int sid) {
    void **slot = hget(&s->words, key);
    Word *w = *slot;
    if (!w) { w = *slot = xmalloc(sizeof(Word)); w->m = model_new(17); }
    int idx = c->dec ? 0 : find(w->mru, w->nm, sid);
    int sym = symbol(c, w->m, c->dec ? 0 : (idx < 0 ? 16 : idx));
    sid = sym < 16 ? w->mru[sym] : string(c, s, sid);
    ifront(w->mru, &w->nm, 16, find(w->mru, w->nm, sid), sid);
    return sid;
}
static int ndigits(uint64_t v) { int n = 1; while (v >= 10) { v /= 10; n++; } return n; }

static void number(Coder *c, BHT *s, uint64_t key, uint64_t *v, int *L) {
    void **slot = hget(&s->fields, key);
    Field *f = *slot;
    if (!f) { f = *slot = xmalloc(sizeof(Field)); f->mode = model_new(10); f->pad = model_new(2); f->lenm = model_new(16); }
    int mode = 0;
    if (!c->dec) {
        mode = 9;
        for (int i = 0; i < f->nm; i++) if (f->mru[i] == *v) { mode = i; break; }
        if (mode == 9 && f->nm) {
            uint64_t a = *v, b = f->mru[0];
            if ((a >= b ? a - b : b - a) < 2000) mode = 8;
        }
    }
    mode = symbol(c, f->mode, mode);
    if (mode < 8) *v = f->mru[mode];
    else if (mode == 8) *v = f->mru[0] + (uint64_t)integer(c, s->m_delta, c->dec ? 0 : (int64_t)(*v - f->mru[0]));
    else {
        int D = c->dec ? symbol(c, s->m_digits, 0) + 1 : (symbol(c, s->m_digits, ndigits(*v) - 1), ndigits(*v));
        int groups = (D + 3) / 4;
        uint64_t g[8], x = *v, out = 0;
        for (int i = groups - 1; i >= 0; i--) { g[i] = x % 10000; x /= 10000; }
        for (int i = 0; i < groups; i++) out = out * 10000 + uniform(c, 10000, c->dec ? 0 : g[i]);
        *v = out;
    }
    int nat = ndigits(*v);
    int padded = symbol(c, f->pad, c->dec ? 0 : (*L != nat));
    *L = padded ? nat + 1 + symbol(c, f->lenm, c->dec ? 0 : *L - nat - 1) : nat;
    int pos = -1;
    for (int i = 0; i < f->nm; i++) if (f->mru[i] == *v) { pos = i; break; }
    if (pos >= 0) memmove(f->mru + 1, f->mru, pos * 8);
    else { int m = f->nm < 8 ? f->nm : 7; memmove(f->mru + 1, f->mru, m * 8); if (f->nm < 8) f->nm++; }
    f->mru[0] = *v;
}

/* one line: encode (text given) or decode (text NULL); the line is written to out either way */
#define MAXT 4096
static int line(Coder *c, BHT *s, const char *text, int len, char *out) {
    static int sid[MAXT], tstart[MAXT], tlen[MAXT], nrun[MAXT], roff[MAXT], overw[MAXT], isover[MAXT];
    static uint64_t rv[65536]; static int rl[65536];
    static char shp[65536];
    int nt = 0, nr = 0, tid = -1, nover = 0, overpos[3];
    if (!c->dec) {
        int i = 0;
        for (;;) {                                               /* split on single spaces, like str.split(" ") */
            int j = i; while (j < len && text[j] != ' ') j++;
            tstart[nt] = i; tlen[nt] = j - i; roff[nt] = nr; nrun[nt] = 0;
            int k = 0, p = i;
            while (p < j) {
                if (text[p] >= '0' && text[p] <= '9') {
                    uint64_t v = 0; int q = p;
                    while (q < j && text[q] >= '0' && text[q] <= '9') { v = v * 10 + (uint64_t)(text[q] - '0'); q++; }
                    rv[nr] = v; rl[nr] = q - p; nr++; nrun[nt]++;
                    shp[k++] = MARK; p = q;
                } else shp[k++] = text[p++];
            }
            sid[nt] = intern(shp, k); nt++;
            if (j >= len) break;
            i = j + 1;
        }
        IVec *b = nt < MAXT ? &s->buckets[nt] : NULL;           /* find a template: exact, or near (1-2 words differ) */
        int best = -1, bestd = 99, bd[3];
        for (int q = 0; b && q < b->n; q++) {
            Tmpl *t = &s->tm[b->a[q]]; int d = 0, dl[3];
            for (int x = 0; x < nt && d <= 2; x++) if (t->ids[x] != sid[x]) { if (d < 3) dl[d] = x; d++; }
            if (!d) { tid = b->a[q]; best = -1; bestd = 0; break; }
            if (d <= 2 && nt >= 4 && d < bestd) { best = b->a[q]; bestd = d; memcpy(bd, dl, sizeof bd); }
        }
        if (tid < 0 && best >= 0) { tid = best; nover = bestd; memcpy(overpos, bd, sizeof bd); }
    }
    Model *m = tmodel(s, s->prev_t);
    int sym = 0;
    if (!c->dec && tid >= 0) { int r = find(s->mtf.a, s->mtf.n, tid); sym = r < 62 ? r + 1 : 63; }
    sym = symbol(c, m, sym);
    Tmpl *T;
    memset(isover, 0, sizeof(int) * (c->dec ? MAXT : (nt + 1)));
    if (sym == 0) {                                              /* brand-new template */
        int n = (int)integer(c, s->m_ntok, c->dec ? 0 : nt);
        if (s->ntm == s->captm) { s->captm = s->captm ? s->captm * 2 : 256; s->tm = realloc(s->tm, s->captm * sizeof(Tmpl)); }
        T = &s->tm[s->ntm]; T->n = n; T->ids = xmalloc(n * sizeof(int));
        for (int i = 0; i < n; i++) T->ids[i] = string(c, s, c->dec ? -1 : sid[i]);
        tid = s->ntm++;
        ipush(&s->buckets[n], tid);
        ipush(&s->mtf, 0); memmove(s->mtf.a + 1, s->mtf.a, (s->mtf.n - 1) * sizeof(int)); s->mtf.a[0] = tid;
        T = &s->tm[tid];
    } else {
        int r = sym == 63 ? (int)uniform(c, s->mtf.n, c->dec ? 0 : find(s->mtf.a, s->mtf.n, tid)) : sym - 1;
        tid = s->mtf.a[r];
        memmove(s->mtf.a + 1, s->mtf.a, r * sizeof(int)); s->mtf.a[0] = tid;
        T = &s->tm[tid];
        int k = symbol(c, s->m_nover, c->dec ? 0 : nover);
        for (int i = 0; i < k; i++) {
            int p = (int)uniform(c, T->n, c->dec ? 0 : overpos[i]);
            int w = c->dec ? -1 : intern(text + tstart[p], tlen[p]);
            overw[p] = slot_word(c, s, ((uint64_t)tid << 16) | p, w);
            isover[p] = 1;
        }
    }
    s->prev_t = tid;
    int o = 0, ri = 0;
    for (int i = 0; i < T->n; i++) {
        if (i) out[o++] = ' ';
        if (isover[i]) { memcpy(out + o, strs[overw[i]].s, strs[overw[i]].len); o += strs[overw[i]].len; continue; }
        Str *sh = &strs[T->ids[i]];
        int j = 0;
        if (!c->dec) ri = roff[i];
        for (int x = 0; x < sh->len; x++) {
            if (sh->s[x] != MARK) { out[o++] = sh->s[x]; continue; }
            uint64_t v = c->dec ? 0 : rv[ri]; int L = c->dec ? 0 : rl[ri];
            number(c, s, ((uint64_t)T->ids[i] << 24) | ((uint64_t)i << 8) | (uint64_t)j, &v, &L);
            char d[32]; int nd = sprintf(d, "%llu", (unsigned long long)v);
            for (int z = nd; z < L; z++) out[o++] = '0';
            memcpy(out + o, d, nd); o += nd;
            j++; ri++;
        }
    }
    return o;
}

/* ------------------------------------------------------------------ test bench */
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

typedef struct { char **l; int *n; int count; size_t bytes; } Lines;
static Lines load(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = xmalloc(sz + 1); if (fread(b, 1, sz, f) != (size_t)sz) exit(1); fclose(f);
    Lines L = { xmalloc(2000 * sizeof(char *)), xmalloc(2000 * sizeof(int)), 0, 0 };
    char *p = b, *end = b + sz;
    while (L.count < 2000) {
        char *q = memchr(p, '\n', end - p); if (!q) q = end;
        L.l[L.count] = p; L.n[L.count] = (int)(q - p); L.bytes += q - p; L.count++;
        if (q == end) break;
        p = q + 1;
    }
    return L;
}

/* encode lines [a,b) as messages with state s; optional decode check with state d; returns total bytes */
static size_t session(BHT *s, BHT *d, Lines *L, int a, int b, Coder *c, char *out) {
    size_t total = 0;
    for (int i = a; i < b; i++) {
        coder_enc(c);
        line(c, s, L->l[i], L->n[i], out);
        size_t nb = coder_finish(c);
        total += nb;
        if (d) {
            Coder dc = {0};
            coder_dec(&dc, c->buf, nb);
            int n = line(&dc, d, NULL, 0, out);
            if (n != L->n[i] || memcmp(out, L->l[i], n)) { fprintf(stderr, "ROUND TRIP FAILED at line %d\n", i); exit(1); }
        }
    }
    return total;
}

static void zstd_speed(Lines *L, int level, double *enc_us, double *dec_us, size_t *bytes) {
    char *dst = malloc(1 << 20), *back = malloc(1 << 20);
    size_t *sz = malloc(L->count * sizeof(size_t)), *off = malloc(L->count * sizeof(size_t));
    int reps = level >= 10 ? 3 : 20;
    double te = 0, td = 0;
    for (int r = 0; r < reps; r++) {
        ZSTD_CCtx *cc = ZSTD_createCCtx();
        ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, level);
        ZSTD_CCtx_setParameter(cc, ZSTD_c_checksumFlag, 0);
        ZSTD_CCtx_setParameter(cc, ZSTD_c_contentSizeFlag, 0);
        ZSTD_CCtx_setParameter(cc, ZSTD_c_dictIDFlag, 0);
        size_t pos = 0; double t0 = now();
        for (int i = 0; i < L->count; i++) {
            ZSTD_inBuffer in = { L->l[i], L->n[i], 0 }; ZSTD_outBuffer ob = { dst + pos, (1 << 20) - pos, 0 };
            while (ZSTD_compressStream2(cc, &ob, &in, ZSTD_e_flush)) ;
            off[i] = pos; sz[i] = ob.pos; pos += ob.pos;
        }
        te += now() - t0;
        ZSTD_DCtx *dc = ZSTD_createDCtx();
        t0 = now();
        for (int i = 0; i < L->count; i++) {
            ZSTD_inBuffer in = { dst + off[i], sz[i], 0 }; ZSTD_outBuffer ob = { back, 1 << 20, 0 };
            ZSTD_decompressStream(dc, &ob, &in);
            if (ob.pos != (size_t)L->n[i] || memcmp(back, L->l[i], ob.pos)) { fprintf(stderr, "zstd round trip failed\n"); exit(1); }
        }
        td += now() - t0;
        *bytes = 0; for (int i = 1000; i < L->count; i++) *bytes += sz[i];
        ZSTD_freeCCtx(cc); ZSTD_freeDCtx(dc);
    }
    *enc_us = te / reps / L->count * 1e6; *dec_us = td / reps / L->count * 1e6;
    free(dst); free(back); free(sz); free(off);
}

int main(void) {
    const char *names[] = { "Linux", "Apache", "HDFS", "OpenSSH" };
    const long py_cold[] = { 7159, 3104, 22888, 3301 }, py_prof[] = { 6706, 2959, 22137, 3015 };
    static char out[1 << 16];
    Coder c = {0};
    printf("BHT in C vs zstd 1.6.0, every log line its own message (stream mode), 2,000 lines per log\n\n");
    printf("%-8s %-24s %14s %15s %15s %13s\n", "log", "", "bytes 1001-2000", "encode us/line", "decode us/line", "encode MB/s");
    for (int k = 0; k < 4; k++) {
        char path[64]; snprintf(path, sizeof path, "logs/%s_2k.log", names[k]);
        Lines L = load(path);
        size_t cold = session(bht_new(), bht_new(), &L, 1000, 2000, &c, out);
        BHT *s = bht_new(), *d = bht_new();
        session(s, d, &L, 0, 1000, &c, out);
        size_t prof = session(s, d, &L, 1000, 2000, &c, out);
        if ((long)cold != py_cold[k] || (long)prof != py_prof[k]) {
            printf("SIZE MISMATCH vs Python: %s cold %zu (py %ld) prof %zu (py %ld)\n", names[k], cold, py_cold[k], prof, py_prof[k]);
        }
        int reps = 20; double te = 0, td = 0;
        for (int r = 0; r < reps; r++) {                        /* speed: whole 2,000-line stream */
            BHT *se = bht_new(), *sd = bht_new();
            uint8_t **msg = malloc(L.count * sizeof(uint8_t *)); size_t *mn = malloc(L.count * sizeof(size_t));
            double t0 = now();
            for (int i = 0; i < L.count; i++) {
                coder_enc(&c); line(&c, se, L.l[i], L.n[i], out);
                mn[i] = coder_finish(&c); msg[i] = malloc(mn[i]); memcpy(msg[i], c.buf, mn[i]);
            }
            te += now() - t0;
            t0 = now();
            for (int i = 0; i < L.count; i++) { Coder dc = {0}; coder_dec(&dc, msg[i], mn[i]); line(&dc, sd, NULL, 0, out); }
            td += now() - t0;
            for (int i = 0; i < L.count; i++) free(msg[i]);
            free(msg); free(mn);
        }
        double eu = te / reps / L.count * 1e6, du = td / reps / L.count * 1e6;
        printf("%-8s %-24s %14zu %15.2f %15.2f %13.1f\n", names[k], "BHT (C)", cold, eu, du, L.bytes / (te / reps) / 1e6);
        printf("%-8s %-24s %14zu %15s %15s %13s\n", "", "BHT + profile (C)", prof, "same", "same", "");
        for (int lv = 19; lv >= 3; lv -= 16) {
            double ze, zd; size_t zb;
            zstd_speed(&L, lv, &ze, &zd, &zb);
            char lab[32]; snprintf(lab, sizeof lab, "zstd stream, level %d", lv);
            printf("%-8s %-24s %14zu %15.2f %15.2f %13.1f\n", "", lab, zb, ze, zd, L.bytes / (ze * L.count / 1e6) / 1e6);
        }
        printf("\n");
    }
    printf("Sizes match the Python version exactly unless a SIZE MISMATCH line is printed above.\n");
    printf("Every BHT message was decoded back to its exact line (checked).\n");
    printf("zstd bytes = lines 1001-2000 after the stream already carried lines 1-1000 (warm, like BHT + profile).\n");
    return 0;
}
