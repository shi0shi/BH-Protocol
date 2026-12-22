/*
 * bh_mini.h - a tiny BH (BHO-style) receiver for small chips like the Arduino Uno.
 * Same packet rules as the moon-base tests, shrunk to fit:
 *
 *   frame  = 0xB7 | header (2 bytes) | nodes (2 bytes each) | CRC-16 (2 bytes)
 *   header = [keyframe flag (1 bit) + sequence number (7 bits)] [dense flag (1 bit) + number of nodes (7 bits)]
 *   node   = 16-bit STACK node: 0 | slot | slot | slot   (5-bit slots, 31 = "bigger number follows")
 *   keyframe body: every channel's value
 *   update body, sparse: (skip, change) pairs; channels the receiver already predicts right cost nothing
 *   update body, dense (Nov 15): every channel's change, no skips (cheaper when most channels moved)
 *   update body, empty (Nov 15): 0 nodes = "nothing changed, I'm alive" (the counter + CRC prove it is fresh)
 * Old (Oct) packets are still valid: they never set the dense flag and never have 0 nodes.
 *
 * Plain C, so the same file runs on the Uno and in the PC test (test_mini.c).
 */
#ifndef BH_MINI_H
#define BH_MINI_H
#include <stdint.h>

#define BH_SYNC_DOWN 0xB7      /* PC -> Uno */
#define BH_SYNC_UP 0xB8        /* Uno -> PC */
#define BH_MAXN 8              /* most nodes in one packet */
#define BH_NCH 2               /* channels: 0 = oxygen (tenths of a percent), 1 = tick counter */

static const uint8_t BH_PREDICT[BH_NCH] = { 0, 1 };   /* 0 = hold ("same as last"), 1 = linear ("keeps going") */

/* CRC-16/CCITT, start 0xFFFF (the same as Python's binascii.crc_hqx(data, 0xFFFF)) */
static uint16_t bh_crc16(const uint8_t *p, uint8_t n) {
    uint16_t c = 0xFFFF;
    for (uint8_t i = 0; i < n; i++) {
        c ^= (uint16_t)p[i] << 8;
        for (uint8_t b = 0; b < 8; b++) c = (c & 0x8000) ? (uint16_t)((c << 1) ^ 0x1021) : (uint16_t)(c << 1);
    }
    return c;
}

/* ---------------------------------------------------------------- frame finder */
typedef struct { uint8_t on, len, need; uint8_t buf[2 + 2 * BH_MAXN + 2]; } BhParser;

/* feed one byte; returns 0 = nothing yet, 1 = good frame in p->buf, 2 = damaged frame */
static uint8_t bh_feed(BhParser *p, uint8_t b) {
    if (!p->on) {
        if (b == BH_SYNC_DOWN) { p->on = 1; p->len = 0; p->need = 2; }
        return 0;
    }
    p->buf[p->len++] = b;
    if (p->len == 2) {
        uint8_t n = p->buf[1] & 127;
        if (n > BH_MAXN || (n == 0 && (p->buf[0] & 0x80 || p->buf[1] & 0x80))) { p->on = 0; return 2; }
        p->need = (uint8_t)(2 + 2 * n + 2);
    }
    if (p->len < p->need) return 0;
    p->on = 0;
    uint16_t got = (uint16_t)((uint16_t)p->buf[p->len - 2] << 8 | p->buf[p->len - 1]);
    return bh_crc16(p->buf, (uint8_t)(p->len - 2)) == got ? 1 : 2;
}

/* ---------------------------------------------------------------- reading slots */
typedef struct { const uint8_t *nodes; uint8_t n, i, ok; } BhSlots;

static int16_t bh_slot(BhSlots *s) {
    if (s->i >= s->n * 3) { s->ok = 0; return 0; }
    uint16_t nd = (uint16_t)((uint16_t)s->nodes[2 * (s->i / 3)] << 8 | s->nodes[2 * (s->i / 3) + 1]);
    uint8_t k = s->i % 3;
    s->i++;
    return (int16_t)((nd >> (10 - 5 * k)) & 31);
}
static uint32_t bh_ue(BhSlots *s) {
    int16_t v = bh_slot(s);
    if (v < 31) return (uint32_t)v;
    uint32_t r = 0; uint8_t sh = 0;
    for (;;) {
        int16_t c = bh_slot(s);
        if (!s->ok || sh > 28) { s->ok = 0; return 0; }
        r |= (uint32_t)(c & 15) << sh; sh += 4;
        if (!(c & 16)) break;
    }
    return 31 + r;
}
static int32_t bh_unzz(uint32_t z) { return (z & 1) ? -(int32_t)((z + 1) / 2) : (int32_t)(z / 2); }

/* ---------------------------------------------------------------- receiver memory */
typedef struct { int32_t last[BH_NCH], prev[BH_NCH]; uint8_t have, seq; } BhState;

static int32_t bh_predict(const BhState *st, uint8_t c) {
    return BH_PREDICT[c] ? 2 * st->last[c] - st->prev[c] : st->last[c];
}

/* use a good frame; returns 1 = accepted (values updated), 0 = not usable (gap, not synced, bad body) */
static uint8_t bh_apply(BhState *st, const uint8_t *buf) {
    uint8_t key = buf[0] >> 7, seq = buf[0] & 127, dense = buf[1] >> 7, n = buf[1] & 127;
    if (key && dense) return 0;
    const uint8_t *nodes = buf + 2;
    for (uint8_t i = 0; i < n; i++) if (nodes[2 * i] & 0x80) return 0;    /* only STACK nodes here */
    BhSlots s = { nodes, n, 0, 1 };
    int32_t v[BH_NCH];
    if (key) {
        for (uint8_t c = 0; c < BH_NCH; c++) v[c] = bh_unzz(bh_ue(&s));
        if (!s.ok) return 0;
        for (uint8_t c = 0; c < BH_NCH; c++) { st->prev[c] = v[c]; st->last[c] = v[c]; }
        st->have = 1; st->seq = seq;
        return 1;
    }
    if (!st->have || seq != ((st->seq + 1) & 127)) return 0;           /* a packet went missing: wait for a keyframe */
    for (uint8_t c = 0; c < BH_NCH; c++) v[c] = bh_predict(st, c);
    if (n == 0) goto done;                                             /* empty: everything as predicted */
    if (dense) {
        for (uint8_t c = 0; c < BH_NCH; c++) { v[c] += bh_unzz(bh_ue(&s)); if (!s.ok) return 0; }
        while (s.i < n * 3) if (bh_slot(&s)) return 0;                 /* padding must be empty */
        goto done;
    }
    uint8_t idx = 0;
    for (;;) {
        uint32_t k = bh_ue(&s);
        if (!s.ok || idx + k > BH_NCH) return 0;
        if (idx + k == BH_NCH) break;                                      /* final skip: done */
        uint8_t c = (uint8_t)(idx + k);
        v[c] += bh_unzz(bh_ue(&s));
        if (!s.ok) return 0;
        idx = (uint8_t)(c + 1);
    }
done:
    for (uint8_t c = 0; c < BH_NCH; c++) { st->prev[c] = st->last[c]; st->last[c] = v[c]; }
    st->seq = seq;
    return 1;
}

/* ---------------------------------------------------------------- promise rule: always a range */
/* the value can't have moved faster than `rate` (tenths per second), so after `age_ms` the truth is in [lo, hi] */
static void bh_range(int32_t v, uint32_t age_ms, uint16_t rate, int32_t *lo, int32_t *hi) {
    if (age_ms > 3600000UL) age_ms = 3600000UL;
    int32_t w = (int32_t)((age_ms * rate + 999) / 1000);
    *lo = v - w; *hi = v + w;
}

/* ---------------------------------------------------------------- sending one value back (Uno -> PC) */
typedef struct { uint8_t s[36]; uint8_t n; } BhOut;
static void bh_put_ue(BhOut *o, uint32_t v) {
    if (v < 31) { o->s[o->n++] = (uint8_t)v; return; }
    o->s[o->n++] = 31; v -= 31;
    for (;;) { o->s[o->n++] = (uint8_t)((v & 15) | (v >> 4 ? 16 : 0)); v >>= 4; if (!v) break; }
}
/* builds a full frame (sync, header, nodes, CRC) carrying up to 3 values as a keyframe; returns its length */
static uint8_t bh_frame_vals(uint8_t *out, uint8_t seq, const int32_t *vals, uint8_t nv) {
    BhOut o; o.n = 0;
    for (uint8_t k = 0; k < nv; k++)
        bh_put_ue(&o, vals[k] >= 0 ? (uint32_t)vals[k] * 2 : (uint32_t)(-vals[k]) * 2 - 1);
    while (o.n % 3) o.s[o.n++] = 0;
    uint8_t nn = o.n / 3;
    out[0] = BH_SYNC_UP; out[1] = (uint8_t)(0x80 | (seq & 127)); out[2] = nn;
    for (uint8_t i = 0; i < nn; i++) {
        uint16_t nd = (uint16_t)(o.s[3 * i] << 10 | o.s[3 * i + 1] << 5 | o.s[3 * i + 2]);
        out[3 + 2 * i] = (uint8_t)(nd >> 8); out[4 + 2 * i] = (uint8_t)nd;
    }
    uint16_t c = bh_crc16(out + 1, (uint8_t)(2 + 2 * nn));
    out[3 + 2 * nn] = (uint8_t)(c >> 8); out[4 + 2 * nn] = (uint8_t)c;
    return (uint8_t)(5 + 2 * nn);
}
static uint8_t bh_frame_one(uint8_t *out, uint8_t seq, int32_t value) { return bh_frame_vals(out, seq, &value, 1); }
#endif
