/* fair_bench.c - BHT (C) against Zstandard (C). Same compiler, flags, machine, lines and history.
 * One thread, all in memory, every message decoded and compared. Lines 1-1000 warm both sides up
 * (untimed); lines 1001-2000 are measured. Times are the median of several runs.
 * Built and run by run_speed.py. Uses bht.c unchanged (its main is renamed away). */
#define ZSTD_STATIC_LINKING_ONLY
#include <stdlib.h>
#include <string.h>
/* count the memory BHT allocates */
static size_t live = 0;
static void *m_calloc(size_t a, size_t b) { size_t n = a * b, *p = calloc(1, n + 16); if (!p) exit(1); p[0] = n; live += n; return (char *)p + 16; }
static void *m_realloc(void *q, size_t n) { size_t *p = q ? (size_t *)((char *)q - 16) : NULL, old = p ? p[0] : 0; p = realloc(p, n + 16); if (!p) exit(1); p[0] = n; live += n - old; return (char *)p + 16; }
static void m_free(void *q) { if (q) { size_t *p = (size_t *)((char *)q - 16); live -= p[0]; free(p); } }
#define calloc m_calloc
#define realloc m_realloc
#define free m_free
#define main bht_old_main
#include "../bht_c/bht.c"
#undef main
#undef calloc
#undef realloc
#undef free
#include <zdict.h>

#define WARM 1000
#define CAP (1 << 20)
static char OUT[1 << 16], ZBUF[CAP], BACK[1 << 16];
static uint8_t *msg[2000]; static size_t msz[2000];

typedef struct { size_t bytes, emem, dmem; double enc, dec; int ok; } Res;

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double median(double *v, int n) { qsort(v, n, sizeof *v, cmpd); return v[n / 2]; }

/* forget the shared string table, so the receiver must build its own */
static void reset_strings(void) { strs = NULL; nstr = capstr = 0; stab = NULL; stabsz = 0; }

static Res run_bht(Lines *L) {
    enum { R = 9 }; double te[R], td[R]; Res x = {0}; x.ok = 1;
    Coder c = {0};
    for (int r = 0; r < R; r++) {
        reset_strings(); size_t base = live; BHT *s = bht_new(); double t0 = 0; x.bytes = 0;
        for (int i = 0; i < L->count; i++) {
            if (i == WARM) t0 = now();
            coder_enc(&c); line(&c, s, L->l[i], L->n[i], OUT);
            msz[i] = coder_finish(&c); msg[i] = malloc(msz[i]); memcpy(msg[i], c.buf, msz[i]);
            if (i >= WARM) x.bytes += msz[i];
        }
        te[r] = now() - t0; x.emem = live - base;
        reset_strings(); base = live; BHT *d = bht_new();
        for (int i = 0; i < L->count; i++) {
            if (i == WARM) t0 = now();
            Coder dc = {0}; coder_dec(&dc, msg[i], msz[i]);
            int n = line(&dc, d, NULL, 0, OUT);
            if (i < WARM || r == 0) if (n != L->n[i] || memcmp(OUT, L->l[i], n)) x.ok = 0;
        }
        td[r] = now() - t0; x.dmem = live - base;
        for (int i = 0; i < L->count; i++) free(msg[i]);
    }
    x.enc = median(te, R) / (L->count - WARM) * 1e6; x.dec = median(td, R) / (L->count - WARM) * 1e6;
    return x;
}

static void set_frame(ZSTD_CCtx *c, int level) {          /* smallest framing zstd offers */
    ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, level);
    ZSTD_CCtx_setParameter(c, ZSTD_c_format, ZSTD_f_zstd1_magicless);
    ZSTD_CCtx_setParameter(c, ZSTD_c_checksumFlag, 0);
    ZSTD_CCtx_setParameter(c, ZSTD_c_contentSizeFlag, 0);
    ZSTD_CCtx_setParameter(c, ZSTD_c_dictIDFlag, 0);
}

/* stream = 1: one long stream, flushed every line. stream = 0: every line on its own. dict may be NULL. */
static Res run_zstd(Lines *L, int level, int stream, const void *dict, size_t dn) {
    int R = level >= 19 ? 5 : 11; double te[11], td[11]; Res x = {0}; x.ok = 1;
    static size_t off[2000];
    for (int r = 0; r < R; r++) {
        ZSTD_CCtx *c = ZSTD_createCCtx(); ZSTD_DCtx *d = ZSTD_createDCtx();
        set_frame(c, level); ZSTD_DCtx_setParameter(d, ZSTD_d_format, ZSTD_f_zstd1_magicless);
        if (dict) { ZSTD_CCtx_loadDictionary(c, dict, dn); ZSTD_DCtx_loadDictionary(d, dict, dn); }
        size_t pos = 0; double t0 = 0; x.bytes = 0;
        for (int i = 0; i < L->count; i++) {
            if (i == WARM) t0 = now();
            size_t n;
            if (stream) {
                ZSTD_inBuffer in = { L->l[i], L->n[i], 0 }; ZSTD_outBuffer ob = { ZBUF + pos, CAP - pos, 0 };
                size_t left = ZSTD_compressStream2(c, &ob, &in, ZSTD_e_flush);
                if (ZSTD_isError(left) || left) x.ok = 0;
                n = ob.pos;
            } else {
                n = ZSTD_compress2(c, ZBUF + pos, CAP - pos, L->l[i], L->n[i]);
                if (ZSTD_isError(n)) { x.ok = 0; n = 0; }
            }
            off[i] = pos; msz[i] = n; pos += n; if (i >= WARM) x.bytes += n;
        }
        te[r] = now() - t0;
        x.emem = ZSTD_sizeof_CCtx(c);
        for (int i = 0; i < L->count; i++) {
            if (i == WARM) t0 = now();
            size_t n;
            if (stream) {
                ZSTD_inBuffer in = { ZBUF + off[i], msz[i], 0 }; ZSTD_outBuffer ob = { BACK, sizeof BACK, 0 };
                if (ZSTD_isError(ZSTD_decompressStream(d, &ob, &in))) x.ok = 0;
                n = ob.pos;
            } else n = ZSTD_decompressDCtx(d, BACK, sizeof BACK, ZBUF + off[i], msz[i]);
            if (n != (size_t)L->n[i] || memcmp(BACK, L->l[i], n)) x.ok = 0;
        }
        td[r] = now() - t0;
        x.dmem = ZSTD_sizeof_DCtx(d);
        ZSTD_freeCCtx(c); ZSTD_freeDCtx(d);
    }
    x.enc = median(te, R) / (L->count - WARM) * 1e6; x.dec = median(td, R) / (L->count - WARM) * 1e6;
    return x;
}

static void row(const char *name, Res x, size_t raw) {
    printf("  %-34s %9zu %7.1f%% %9.2f %9.2f %9zu %9zu %s\n", name, x.bytes, 100.0 * x.bytes / raw,
           x.enc, x.dec, x.emem / 1024, x.dmem / 1024, x.ok ? "" : "ROUND TRIP FAILED");
}

int main(int argc, char **argv) {
    const int levels[] = { 1, 3, 9, 19 }; const size_t dsizes[] = { 4096, 16384, 65536, 112640 };
    printf("zstd %s. Bytes and times are for lines 1001-2000. Memory in KB (BHT: its model; zstd: its context).\n", ZSTD_versionString());
    for (int a = 1; a < argc; a++) {
        Lines L = load(argv[a]);
        int usable = L.count > WARM;
        for (int i = 0; i < L.count; i++) if (L.n[i] > 4000) usable = 0;
        if (!usable) { printf("\n%s: SKIPPED (needs over 1000 lines, none longer than 4000 bytes)\n", argv[a]); continue; }
        size_t raw = 0; for (int i = WARM; i < L.count; i++) raw += L.n[i];
        printf("\n%s  (%zu raw bytes)\n  %-34s %9s %8s %9s %9s %9s %9s\n", argv[a], raw,
               "one message per line", "bytes", "of raw", "enc us", "dec us", "enc KB", "dec KB");
        row("BHT", run_bht(&L), raw);

        /* dictionary: trained on lines 1-1000 only; keep the size that does best at level 19 */
        static char samples[CAP * 2]; static size_t sl[WARM]; size_t sp = 0;
        for (int i = 0; i < WARM; i++) { memcpy(samples + sp, L.l[i], L.n[i]); sl[i] = L.n[i]; sp += L.n[i]; }
        static char best[112640], trial[112640]; size_t bn = 0, bb = (size_t)-1;
        for (int k = 0; k < 4; k++) {
            size_t n = ZDICT_trainFromBuffer(trial, dsizes[k], samples, sl, WARM);
            if (ZDICT_isError(n)) continue;
            Res t = run_zstd(&L, 19, 0, trial, n);
            if (t.ok && t.bytes < bb) { bb = t.bytes; bn = n; memcpy(best, trial, n); }
        }
        char name[64];
        for (int k = 0; k < 4; k++) { snprintf(name, sizeof name, "zstd -%d stream", levels[k]); row(name, run_zstd(&L, levels[k], 1, NULL, 0), raw); }
        for (int k = 0; k < 4 && bn; k++) { snprintf(name, sizeof name, "zstd -%d stream + dict", levels[k]); row(name, run_zstd(&L, levels[k], 1, best, bn), raw); }
        for (int k = 0; k < 4 && bn; k++) { snprintf(name, sizeof name, "zstd -%d each line alone + dict", levels[k]); row(name, run_zstd(&L, levels[k], 0, best, bn), raw); }
        if (bn) printf("  (dictionary used: %zu bytes, not counted in the sizes)\n", bn);

        /* the other situation: waiting and sending all 1000 lines as one block */
        const char *start = L.l[WARM]; size_t blen = (L.l[L.count - 1] + L.n[L.count - 1]) - start;
        static char big[CAP * 2];
        ZSTD_CCtx *c = ZSTD_createCCtx(); ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 19);
        ZSTD_CCtx_refPrefix(c, L.l[0], start - L.l[0]);
        size_t n = ZSTD_compress2(c, big, sizeof big, start, blen);
        if (!ZSTD_isError(n)) printf("  %-34s %9zu   (all 1000 lines in one block; BHT has no such mode)\n", "zstd -19 BULK", n);
        ZSTD_freeCCtx(c);
    }
    return 0;
}
