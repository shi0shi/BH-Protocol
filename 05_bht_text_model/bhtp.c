/* bhtp.c - BHT-P: BH text with a predictor (Oct 21, 2026). Job 2: "a small model guesses what comes next, BHT sends
 * 'right' or the fix". This is that idea done with an arithmetic coder: every letter is sent as 8 yes/no answers, and
 * each answer costs almost nothing when the guess was confident and right (-log2 of the guessed odds).
 *
 * THE GUESSERS (all whole-number maths, so sender and receiver always agree exactly):
 *   letters before:  0, 1, 2, 3, 4, 6 letters of context
 *   word guessers:   the current word so far; the current word so far + the previous word (word pairs)
 *   teacher (option) a small learned network (bhtp_teacher_*), trained on the RTX 3090; it is one more input
 * A MIXER learns how much to trust each guesser in each situation, then a second stage (SSE) corrects the mixer's
 * odds from the last letter. Everything learns while it sends ("stream"), or can be frozen ("profile only": every
 * message then decodes on its own, nothing depends on earlier messages).
 *
 * MESSAGES: each message is coded on its own into whole bytes (like an SMS). It ends with a newline (coded like any
 * letter). The coder writes the fewest final bytes possible and drops trailing zero bytes (the receiver pads zeros),
 * so a short message costs little extra.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NM 8                 /* context guessers */
#define NIN (NM + 4)         /* + match (2 inputs) + teacher + bias */
#define MB (1 << 22)         /* match model: text memory (bytes) */
#define MH (1 << 20)         /* match model: hash of the last 6 letters -> where they were seen last */
#define TERM 10              /* message end = newline */

static int16_t ST[4096];     /* stretch(p) = ln(p/(1-p)), scaled */
static int tables_ready = 0;

static int squash(int d) {   /* inverse of stretch: d in about -2047..2047 -> p in 1..4095 */
    if (d > 2047) d = 2047;
    if (d < -2047) d = -2047;
    static const int t[33] = {1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994,
                              3348, 3607, 3785, 3901, 3975, 4024, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
    int w = d & 127;
    d = (d >> 7) + 16;
    return (t[d] * (128 - w) + t[d + 1] * w + 64) >> 7;
}
static void init_tables(void) {
    if (tables_ready) return;
    int pi = 0;
    for (int x = -2047; x <= 2047; x++) {
        int v = squash(x);
        for (int j = pi; j <= v; j++) ST[j] = (int16_t)x;
        pi = v + 1;
    }
    for (int j = pi; j < 4096; j++) ST[j] = 2047;
    tables_ready = 1;
}
static inline uint32_t hmix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
}

/* ------------------------------------------------------------------ teacher (optional small network)
 * Input: the last TL letters, each looked up in an embedding table (TE numbers each, int8). One hidden layer of TH
 * units (int8 weights, int32 sums, shift, clamp 0..255), then 256 outputs (int8 weights) = logits for the next byte.
 * Logits -> odds with a whole-number exp table, so every computer gets the same odds. Trained by bht_teacher_train.py. */
typedef struct {
    int TL, TE, TH, sh1, sh2;
    int8_t *emb;     /* 256 x TE */
    int8_t *w1;      /* TH x (TL*TE) */
    int32_t *b1;     /* TH */
    int8_t *w2;      /* 256 x TH */
    int32_t *b2;     /* 256 */
    uint32_t cum[257];          /* odds of every next byte for the current position (sum = 2^16 or so) */
} Teacher;

static const uint16_t EXP2[64] = {  /* 2^(i/8) * 256, i = 0..63 rounded (whole-number exp table) */
    256, 279, 304, 332, 362, 395, 431, 470, 512, 558, 609, 664, 724, 790, 861, 939, 1024, 1117, 1218, 1328, 1448, 1579,
    1722, 1878, 2048, 2233, 2435, 2656, 2896, 3158, 3444, 3756, 4096, 4467, 4871, 5312, 5793, 6317, 6889, 7512, 8192,
    8933, 9742, 10624, 11585, 12634, 13777, 15024, 16384, 17867, 19484, 21247, 23170, 25268, 27554, 30048, 32768, 35734,
    38968, 42495, 46341, 50535, 55109, 60097};

static void teacher_run(Teacher *t, const uint8_t *hist /* hist[0] = last byte */) {
    int nin = t->TL * t->TE;
    int32_t x[512]; int32_t hdn[1024];
    for (int k = 0; k < t->TL; k++)
        for (int j = 0; j < t->TE; j++) x[k * t->TE + j] = t->emb[hist[k] * t->TE + j];
    for (int u = 0; u < t->TH; u++) {
        int32_t s = t->b1[u];
        const int8_t *w = t->w1 + (size_t)u * nin;
        for (int i = 0; i < nin; i++) s += w[i] * x[i];
        s >>= t->sh1;
        hdn[u] = s < 0 ? 0 : (s > 255 ? 255 : s);
    }
    int32_t lg[256], mx = -(1 << 30);
    for (int o = 0; o < 256; o++) {
        int32_t s = t->b2[o];
        const int8_t *w = t->w2 + (size_t)o * t->TH;
        for (int u = 0; u < t->TH; u++) s += w[u] * hdn[u];
        lg[o] = s >> t->sh2;            /* logit in 1/8 of a bit (log2) */
        if (lg[o] > mx) mx = lg[o];
    }
    t->cum[0] = 0;
    for (int o = 0; o < 256; o++) {
        int d = mx - lg[o];             /* 0 = most likely */
        uint32_t v = d >= 128 ? 1 : ((uint32_t)(EXP2[63 - (d & 63)] >> (8 * (d >> 6))) >> 6) + 1;   /* ~ 2^(-d/8) */
        t->cum[o + 1] = t->cum[o] + v;
    }
}
/* odds that the next bit is 1, given the bits of this byte so far (c0 = 1 followed by those bits) */
static int teacher_p(const Teacher *t, int c0) {
    int bits = 0; for (int v = c0; v > 1; v >>= 1) bits++;
    int lo = (c0 - (1 << bits)) << (8 - bits), span = 1 << (8 - bits), mid = lo + span / 2;
    uint64_t n1 = t->cum[lo + span] - t->cum[mid], n = t->cum[lo + span] - t->cum[lo];
    int p = (int)((n1 * 4096 + n / 2) / (n ? n : 1));
    return p < 1 ? 1 : (p > 4095 ? 4095 : p);
}

/* ------------------------------------------------------------------ the model */
typedef struct {
    int nbits, limit, lr, learn;
    uint16_t *P[NM]; uint8_t *N[NM];
    uint32_t hctx[NM], idx[NM];
    int st[NIN];
    int32_t *W;                  /* 256 weight sets (by c0) x NIN */
    uint16_t *A1;                /* SSE: (last byte, c0) x 33 */
    int a1i, a1w;
    uint16_t *A2;                /* SSE 2: hash of (last 2 bytes, c0) x 33 */
    int a2i, a2w;
    uint8_t *buf; uint32_t *mt; uint32_t bpos, mptr, mlen; int mbit, mexp;   /* match model */
    uint16_t MP[64][2];          /* match: odds the predicted bit is right, by (length, expected bit) */
    int mctx;
    int pmix, pr;
    uint8_t hist[16];
    uint32_t word, pword;
    int c0;
    Teacher *T; int use_teacher;
    /* arithmetic coder */
    uint32_t x1, x2, x;
    uint8_t *out; size_t pos, cap; const uint8_t *in; size_t ilen, ipos;
} M;

static int DT[1024];

M *bhtp_new(int nbits, int limit, int lr) {
    init_tables();
    for (int i = 0; i < 1024; i++) DT[i] = 65536 * 2 / (2 * i + 3);
    M *m = (M *)calloc(1, sizeof(M));
    m->nbits = nbits; m->limit = limit; m->lr = lr; m->learn = 1;
    for (int i = 0; i < NM; i++) {
        m->P[i] = (uint16_t *)malloc(sizeof(uint16_t) << nbits);
        m->N[i] = (uint8_t *)calloc((size_t)1 << nbits, 1);
        for (size_t j = 0; j < ((size_t)1 << nbits); j++) m->P[i][j] = 32768;
    }
    m->W = (int32_t *)malloc(sizeof(int32_t) * 256 * NIN);
    for (int i = 0; i < 256 * NIN; i++) m->W[i] = (1 << 16) / NM;
    m->A1 = (uint16_t *)malloc(sizeof(uint16_t) * 65536 * 33);
    m->A2 = (uint16_t *)malloc(sizeof(uint16_t) * 65536 * 33);
    for (int c = 0; c < 65536; c++)
        for (int j = 0; j < 33; j++) m->A1[c * 33 + j] = m->A2[c * 33 + j] = (uint16_t)(squash((j - 16) * 128) * 16);
    m->buf = (uint8_t *)calloc(MB, 1); m->mt = (uint32_t *)calloc(MH, 4);
    for (int i = 0; i < 64; i++) { m->MP[i][0] = 32768; m->MP[i][1] = 32768; }
    return m;
}
void bhtp_free(M *m) {
    if (!m) return;
    for (int i = 0; i < NM; i++) { free(m->P[i]); free(m->N[i]); }
    free(m->W); free(m->A1); free(m->A2); free(m->buf); free(m->mt);
    if (m->T) { free(m->T->emb); free(m->T->w1); free(m->T->b1); free(m->T->w2); free(m->T->b2); free(m->T); }
    free(m);
}
void bhtp_set_learn(M *m, int on) { m->learn = on; }
void bhtp_use_teacher(M *m, int on) { m->use_teacher = on && m->T; }

/* teacher weights from Python: hdr = {TL, TE, TH, sh1, sh2} */
int bhtp_set_teacher(M *m, const int *hdr, const int8_t *emb, const int8_t *w1, const int32_t *b1, const int8_t *w2,
                     const int32_t *b2) {
    Teacher *t = (Teacher *)calloc(1, sizeof(Teacher));
    t->TL = hdr[0]; t->TE = hdr[1]; t->TH = hdr[2]; t->sh1 = hdr[3]; t->sh2 = hdr[4];
    if (t->TL * t->TE > 512 || t->TH > 1024 || t->TL > 16) { free(t); return -1; }
    size_t ne = 256 * (size_t)t->TE, n1 = (size_t)t->TH * t->TL * t->TE, n2 = 256 * (size_t)t->TH;
    t->emb = (int8_t *)malloc(ne); memcpy(t->emb, emb, ne);
    t->w1 = (int8_t *)malloc(n1); memcpy(t->w1, w1, n1);
    t->b1 = (int32_t *)malloc(4 * (size_t)t->TH); memcpy(t->b1, b1, 4 * (size_t)t->TH);
    t->w2 = (int8_t *)malloc(n2); memcpy(t->w2, w2, n2);
    t->b2 = (int32_t *)malloc(4 * 256); memcpy(t->b2, b2, 4 * 256);
    m->T = t; m->use_teacher = 1;
    return 0;
}

static int is_wordch(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '\'' || c >= 128; }

static void byte_contexts(M *m) {
    const uint8_t *h = m->hist;
    uint32_t c1 = h[0], c2 = h[1], c3 = h[2], c4 = h[3], c5 = h[4], c6 = h[5];
    m->hctx[0] = 0;
    m->hctx[1] = hmix(0x100000u | c1);
    m->hctx[2] = hmix(0x200000u | (c1 << 8) | c2);
    m->hctx[3] = hmix(0x3000000u ^ ((c1 << 16) | (c2 << 8) | c3));
    m->hctx[4] = hmix(0x4000000u ^ hmix((c1 << 24) | (c2 << 16) | (c3 << 8) | c4));
    m->hctx[5] = hmix(0x5000000u ^ (hmix((c1 << 24) | (c2 << 16) | (c3 << 8) | c4) + hmix((c5 << 8) | c6)));
    m->hctx[6] = hmix(0x6000000u ^ m->word);
    m->hctx[7] = hmix(0x7000000u ^ (m->word * 0x2f0b4c4dU + hmix(m->pword)));
    if (m->use_teacher) teacher_run(m->T, m->hist);
}
static uint32_t mhash(const M *m) {
    uint32_t h = 0;
    for (int i = 0; i < 6; i++) h = (h + m->hist[i] + 1) * 0x2f0b4c4dU;
    return hmix(h) >> 12;    /* 20 bits */
}
/* match model, at the start of each byte: if the last 6 letters were seen before, guess the letter that came next */
static void match_byte(M *m) {
    if (m->mlen > 0 && m->mptr < m->bpos && m->buf[m->mptr % MB] == m->hist[0]) { m->mlen++; m->mptr++; }
    else m->mlen = 0;
    uint32_t h = mhash(m);
    if (m->mlen == 0) {
        uint32_t p = m->mt[h];
        if (p > 0 && p < m->bpos && m->bpos - p < MB) { m->mptr = p; m->mlen = 1; }
    }
    if (m->learn) m->mt[h] = m->bpos;      /* frozen: remember nothing new (Oct 22 fix) */
    m->mexp = m->mlen ? m->buf[m->mptr % MB] : -1;
}
static void reset_history(M *m) {
    memset(m->hist, TERM, sizeof(m->hist));
    m->word = 0; m->pword = 0; m->c0 = 1;
    m->mlen = 0;
    byte_contexts(m);
    match_byte(m);
}

static int predict(M *m) {
    const int c0 = m->c0;
    for (int i = 0; i < NM; i++) {
        uint32_t ix = hmix(m->hctx[i] + (uint32_t)c0 * 0x9E3779B1U) >> (32 - m->nbits);
        m->idx[i] = ix;
        m->st[i] = ST[m->P[i][ix] >> 4];
    }
    /* match input: is the guessed letter still consistent with the bits so far? */
    m->mctx = -1; m->st[NM] = m->st[NM + 1] = 0;
    if (m->mexp >= 0) {
        int bits = 0; for (int v = c0; v > 1; v >>= 1) bits++;
        if (((m->mexp | 256) >> (8 - bits)) == c0) {
            int eb = (m->mexp >> (7 - bits)) & 1, L = m->mlen > 31 ? 31 : (int)m->mlen;
            m->mctx = L * 2 + eb; m->mbit = eb;
            int pr = m->MP[L][eb] >> 4; if (pr < 1) pr = 1;
            int stv = ST[pr];
            m->st[NM] = eb ? stv : -stv;              /* odds the next bit is 1 */
            m->st[NM + 1] = eb ? 256 : -256;
        }
    }
    m->st[NM + 2] = m->use_teacher ? ST[teacher_p(m->T, c0)] : 0;
    m->st[NM + 3] = 256;
    const int32_t *w = m->W + (size_t)c0 * NIN;
    int64_t dot = 0;
    for (int i = 0; i < NIN; i++) dot += (int64_t)w[i] * m->st[i];
    m->pmix = squash((int)(dot >> 16));
    /* SSE on (last byte, c0) */
    int s = ST[m->pmix] + 2048, lo = s >> 7, wgt = s & 127;
    m->a1i = ((m->hist[0] << 8) | c0) * 33 + lo; m->a1w = wgt;
    int pa = (m->A1[m->a1i] * (128 - wgt) + m->A1[m->a1i + 1] * wgt) >> 11;
    m->a2i = (int)((hmix((m->hist[0] << 16) | (m->hist[1] << 8) | 0x1000000u) + c0 * 0x9E3779B1U) >> 16) * 33 + lo; m->a2w = wgt;
    int pb = (m->A2[m->a2i] * (128 - wgt) + m->A2[m->a2i + 1] * wgt) >> 11;
    int p = (2 * m->pmix + 3 * pa + 3 * pb + 4) >> 3;
    if (p < 1) p = 1;
    if (p > 4095) p = 4095;
    m->pr = p;
    return p;
}
static void update(M *m, int y) {
    if (m->learn) {
        for (int i = 0; i < NM; i++) {
            uint32_t ix = m->idx[i];
            int n = m->N[i][ix];
            int p = m->P[i][ix];
            p += (int)(((int64_t)((y << 16) - p) * DT[n]) >> 16);
            m->P[i][ix] = (uint16_t)(p < 32 ? 32 : (p > 65503 ? 65503 : p));
            if (n < m->limit) m->N[i][ix] = (uint8_t)(n + 1);
        }
        int err = ((y << 12) - m->pmix) * m->lr;
        int32_t *w = m->W + (size_t)m->c0 * NIN;
        for (int i = 0; i < NIN; i++) w[i] += (m->st[i] * err) >> 13;
        int g = (y << 16) + (y << 5) - y - y;
        m->A1[m->a1i] += (g - m->A1[m->a1i]) * (128 - m->a1w) >> 13;
        m->A1[m->a1i + 1] += (g - m->A1[m->a1i + 1]) * m->a1w >> 13;
        m->A2[m->a2i] += (g - m->A2[m->a2i]) * (128 - m->a2w) >> 13;
        m->A2[m->a2i + 1] += (g - m->A2[m->a2i + 1]) * m->a2w >> 13;
        if (m->mctx >= 0) {
            uint16_t *q = &m->MP[m->mctx >> 1][m->mctx & 1];
            int right = (y == m->mbit);
            *q += (((right << 16) - *q) * 3) >> 6;
            if (*q < 64) *q = 64;
        }
    }
    m->c0 = (m->c0 << 1) | y;
    if (m->c0 >= 256) {
        int c = m->c0 & 255;
        memmove(m->hist + 1, m->hist, sizeof(m->hist) - 1);
        m->hist[0] = (uint8_t)c;
        if (is_wordch(c)) {
            int lc = (c >= 'A' && c <= 'Z') ? c + 32 : c;
            m->word = (m->word + (uint32_t)lc + 1) * 0x3D4D51CBU;
        } else if (m->word) {
            m->pword = m->word; m->word = 0;
        }
        m->c0 = 1;
        /* Oct 22 fix: in frozen mode (learn off) the match model's text memory is frozen too. Before, it kept
           recording every message, so "frozen" messages leaned on earlier ones: one lost message -> wrong text. */
        if (m->learn) { m->buf[m->bpos % MB] = (uint8_t)c; m->bpos++; }
        byte_contexts(m);
        match_byte(m);
    }
}

/* ------------------------------------------------------------------ binary arithmetic coder (32-bit, no carries) */
static void out_byte(M *m, uint8_t b) { if (m->pos < m->cap) m->out[m->pos] = b; m->pos++; }
static void enc_bit(M *m, int y) {
    int p = predict(m);
    uint32_t xmid = m->x1 + (uint32_t)(((uint64_t)(m->x2 - m->x1) * (uint32_t)p) >> 12);
    if (y) m->x2 = xmid; else m->x1 = xmid + 1;
    update(m, y);
    while (((m->x1 ^ m->x2) & 0xff000000U) == 0) { out_byte(m, (uint8_t)(m->x2 >> 24)); m->x1 <<= 8; m->x2 = (m->x2 << 8) | 255; }
}
static uint8_t in_byte(M *m) { return m->ipos < m->ilen ? m->in[m->ipos++] : 0; }
static int dec_bit(M *m) {
    int p = predict(m);
    uint32_t xmid = m->x1 + (uint32_t)(((uint64_t)(m->x2 - m->x1) * (uint32_t)p) >> 12);
    int y = m->x <= xmid;
    if (y) m->x2 = xmid; else m->x1 = xmid + 1;
    update(m, y);
    while (((m->x1 ^ m->x2) & 0xff000000U) == 0) { m->x1 <<= 8; m->x2 = (m->x2 << 8) | 255; m->x = (m->x << 8) | in_byte(m); }
    return y;
}

/* code one message (no newline inside); returns its size in bytes */
size_t bhtp_encode(M *m, const uint8_t *msg, size_t len, uint8_t *out, size_t cap) {
    reset_history(m);
    m->x1 = 0; m->x2 = 0xffffffffU; m->out = out; m->pos = 0; m->cap = cap;
    for (size_t i = 0; i <= len; i++) {
        int c = i < len ? msg[i] : TERM;
        for (int b = 7; b >= 0; b--) enc_bit(m, (c >> b) & 1);
    }
    /* fewest final bytes: a value in [x1, x2] whose tail is all zeros (the receiver pads zeros) */
    for (int k = 1; k <= 4; k++) {
        uint32_t unit = k == 4 ? 1 : (1U << (32 - 8 * k));
        uint64_t v = ((uint64_t)m->x1 + unit - 1) / unit * unit;
        if (v <= m->x2) {
            for (int j = 0; j < k; j++) out_byte(m, (uint8_t)(v >> (24 - 8 * j)));
            break;
        }
    }
    size_t n = m->pos < cap ? m->pos : cap;
    while (n > 1 && out[n - 1] == 0) n--;   /* trailing zeros are implied (keep at least one byte) */
    return m->pos > cap ? m->pos : n;
}
/* decode one message; returns its length (without the newline), or -1 if it ran past maxlen */
long bhtp_decode(M *m, const uint8_t *in, size_t ilen, uint8_t *msg, size_t maxlen) {
    reset_history(m);
    m->x1 = 0; m->x2 = 0xffffffffU; m->in = in; m->ilen = ilen; m->ipos = 0; m->x = 0;
    for (int i = 0; i < 4; i++) m->x = (m->x << 8) | in_byte(m);
    size_t n = 0;
    for (;;) {
        int c = 0;
        for (int b = 0; b < 8; b++) c = (c << 1) | dec_bit(m);
        if (c == TERM) return (long)n;
        if (n >= maxlen) return -1;
        msg[n++] = (uint8_t)c;
    }
}
/* learn from text without sending it (builds a profile): same steps as coding, output thrown away */
void bhtp_train(M *m, const uint8_t *msg, size_t len) {
    uint8_t tmp[64];
    reset_history(m);
    m->x1 = 0; m->x2 = 0xffffffffU; m->out = tmp; m->pos = 0; m->cap = 0;
    for (size_t i = 0; i <= len; i++) {
        int c = i < len ? msg[i] : TERM;
        for (int b = 7; b >= 0; b--) enc_bit(m, (c >> b) & 1);
    }
}
/* cost in 1/1000 bits of coding this message with the current state (and learning from it if learn is on) */
long bhtp_cost(M *m, const uint8_t *msg, size_t len) {
    long tot = 0;
    reset_history(m);
    for (size_t i = 0; i <= len; i++) {
        int c = i < len ? msg[i] : TERM;
        for (int b = 7; b >= 0; b--) {
            int y = (c >> b) & 1, p = predict(m);
            int q = y ? p : 4096 - p;
            /* -log2(q/4096) * 1000 via a small loop (exact enough for reports) */
            double l = 0; { double v = q / 4096.0; while (v < 0.5) { v *= 2; l += 1; } l += (1 - v) * 1.4427 * (1 + (1 - v) / 2); }
            tot += (long)(l * 1000);
            update(m, y);
        }
    }
    return tot;
}
/* test hook: the teacher's odds (counts) for every next byte after hist (hist[0] = last byte) */
int bhtp_teacher_odds(M *m, const uint8_t *hist, uint32_t *out) {
    if (!m->T) return -1;
    teacher_run(m->T, hist);
    for (int o = 0; o < 256; o++) out[o] = m->T->cum[o + 1] - m->T->cum[o];
    return 0;
}

/* ------------------------------------------------------------------ Oct 22: next-letter odds (mind keyboard)
   The odds of EVERY possible next byte, without sending anything: a keyboard can put likely letters closer.
   bhtp_begin() starts a message, bhtp_feed() adds one letter (the model learns from it only if learn is on),
   bhtp_next_odds() fills out[256] with P(next byte). Nothing in the model changes while asking. */
void bhtp_begin(M *m) { reset_history(m); }
void bhtp_feed(M *m, int c) {
    for (int b = 7; b >= 0; b--) { predict(m); update(m, (c >> b) & 1); }
}
void bhtp_next_odds(M *m, double *out) {
    double pn[512]; pn[1] = 1.0;
    int save = m->c0;
    for (int c0 = 1; c0 < 256; c0++) {
        m->c0 = c0;
        double p1 = predict(m) / 4096.0;
        pn[2 * c0 + 1] = pn[c0] * p1; pn[2 * c0] = pn[c0] * (1.0 - p1);
    }
    m->c0 = save;
    for (int b = 0; b < 256; b++) out[b] = pn[256 + b];
}
