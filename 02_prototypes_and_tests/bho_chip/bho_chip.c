/*
 * bho_chip.c - BHO display decoder for tiny chips (Raspberry Pi Pico, ESP32, ...).
 *
 * - No malloc, no framebuffer, no C library: about 3 KB of RAM for the whole screen state.
 * - The board supplies two functions: bho_window(x, y, w, h) sets a drawing window on the
 *   screen, and bho_push(colour) sends one pixel into it (this is how SPI screens like the
 *   ST7789 work).
 * - Only what changed is redrawn: single digits, the changed part of a bar, one column of
 *   the sweep chart.
 * - Never wrong: a packet with a bad CRC or a missing sequence number freezes the screen and
 *   greys out every number ("STALE") until the next keyframe arrives.
 *
 * Packet: [key flag + 7-bit sequence] [body length in nodes] [body: 16-bit STACK nodes, three
 * 5-bit slots each] [CRC-16 CCITT], big-endian.
 */
#include <stdint.h>
#include "bho_chip.h"
#include "font.h"

void bho_window(int x, int y, int w, int h);   /* supplied by the board */
void bho_push(uint16_t colour);               /* supplied by the board */

enum { K_LABEL, K_NUMBER, K_BAR, K_CHART, K_CLOCK, K_STATUS };
enum { C_BLACK, C_NAVY, C_WHITE, C_GREEN, C_RED, C_ORANGE, C_GREY, C_SKY, C_DARK };
static const uint16_t PAL[9] = {0x0000, 0x10A6, 0xFFFF, 0x07E0, 0xF800, 0xFD20, 0x8410, 0x2D7F, 0x18E3};
#define BG PAL[C_DARK]
#define MAXW 40
#define MAXC 12
#define MAXT 24

typedef struct {
    uint8_t kind, tlen;
    int16_t a, b, c, d, e;          /* meaning depends on kind */
    uint8_t text[MAXT];             /* label text, or what a number/clock currently shows */
    uint16_t shown_col;
    int16_t s1, s2;                 /* bar: filled width; chart: cursor, last y */
    int32_t shown_val;
} Widget;

typedef struct { int8_t dec, pred; int32_t lo, hi, bmin, bmax, val, prev; } Channel;

#ifdef BHO_SECURE
#include "bhk.h"
static uint8_t KMAC[32], KENC[32], PANEL, have_ctr;
static uint64_t last_ctr;
static uint32_t rejected;
static uint8_t clear_body[512];                       /* decrypted body (up to 255 nodes) */
void bho_set_key(const uint8_t master[32], uint8_t panel) {   /* 256-bit master key, from pairing */
    bhk_derive(master, KMAC, KENC);
    PANEL = panel; have_ctr = 0; last_ctr = 0;
}
uint32_t bho_rejected(void) { return rejected; }
static int same_tag(const uint8_t *a, const uint8_t *b) {
    uint8_t d = 0;                                     /* constant-time compare */
    for (int i = 0; i < BHK_TAG; i++) d |= (uint8_t)(a[i] ^ b[i]);
    return d == 0;
}
#endif

static Widget W[MAXW];
static Channel C[MAXC];
static uint8_t nw, nc, stale = 1, have_key, status_mode = 255, drawn;
#ifndef BHO_SECURE
static uint8_t expect;
#endif

/* ---------------------------------------------------------------- slots */
static const uint8_t *sb;
static int sn, sp, serr;            /* bytes, total slots, position, error */

static int slot(void) {
    if (sp >= sn) { serr = 1; return 0; }
    int i = sp++, node = (sb[2 * (i / 3)] << 8) | sb[2 * (i / 3) + 1];
    return (node >> (10 - 5 * (i % 3))) & 31;
}
static int32_t ue(void) {
    int32_t v = slot();
    if (v < 31) return v;
    uint32_t out = 0; int shift = 0, s;
    do { s = slot(); out |= (uint32_t)(s & 15) << shift; shift += 4; } while ((s & 16) && !serr && shift < 32);
    return (int32_t)(31 + out);
}
static int32_t unzz(int32_t z) { return (z & 1) ? -((z + 1) >> 1) : (z >> 1); }

#ifndef BHO_SECURE
static uint16_t crc16(const uint8_t *p, int n) {
    uint16_t crc = 0xFFFF;
    while (n--) {
        crc ^= (uint16_t)(*p++) << 8;
        for (int k = 0; k < 8; k++) crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
    return crc;
}
#endif

/* ---------------------------------------------------------------- drawing */
static void fill(int x, int y, int w, int h, uint16_t col) {
    if (w <= 0 || h <= 0) return;
    bho_window(x, y, w, h);
    for (int32_t i = (int32_t)w * h; i > 0; i--) bho_push(col);
}

static void draw_char(int x, int y, uint8_t code, int s, uint16_t fg, uint16_t bg) {
    bho_window(x, y, 6 * s, 8 * s);
    for (int r = 0; r < 8 * s; r++) {
        int gy = r / s;
        uint8_t row = (gy < 7 && code < BHO_NCHARS) ? BHO_FONT[code][gy] : 0;
        for (int q = 0; q < 6 * s; q++) {
            int gx = q / s;
            bho_push((gx < 5 && ((row >> (4 - gx)) & 1)) ? fg : bg);
        }
    }
}

static uint16_t status_bg(void) {
    return status_mode == 1 ? PAL[C_RED] : status_mode == 2 ? PAL[C_ORANGE] : PAL[C_NAVY];
}
static uint16_t bg_at(int y) { return y < 20 ? status_bg() : BG; }

/* write value as character codes (' '=0, '0'..'9'=1..10, '.'=11, '-'=12, ':'=13), right-aligned */
static void format_num(int32_t v, int dec, uint8_t *out, int n) {
    uint8_t tmp[12]; int k = 0, neg = v < 0;
    uint32_t u = neg ? (uint32_t)(-v) : (uint32_t)v;
    do {
        if (dec > 0 && k == dec) tmp[k++] = 11;
        tmp[k++] = (uint8_t)(1 + u % 10); u /= 10;
    } while ((u || k <= dec) && k < 11);
    if (neg && k < 12) tmp[k++] = 12;
    for (int i = 0; i < n; i++) out[i] = 0;
    for (int i = 0; i < k && i < n; i++) out[n - 1 - i] = tmp[i];
}
static void format_clock(int32_t sec, uint8_t *out) {
    int32_t h = sec / 3600, m = (sec / 60) % 60, s = sec % 60;
    int32_t parts[3] = {h % 100, m, s};
    for (int i = 0; i < 3; i++) {
        out[3 * i] = (uint8_t)(1 + parts[i] / 10);
        out[3 * i + 1] = (uint8_t)(1 + parts[i] % 10);
        if (i < 2) out[3 * i + 2] = 13;
    }
}

static int in_alarm(const Channel *ch) { return ch->val < ch->lo || ch->val > ch->hi; }

static void draw_widget(Widget *w, int force) {
    switch (w->kind) {
    case K_STATUS:
        fill(w->a, w->b, w->c, w->d, status_bg());
        break;
    case K_LABEL:
        for (int i = 0; i < w->tlen; i++)
            draw_char(w->a + 6 * w->d * i, w->b, w->text[i], w->d, PAL[w->c], bg_at(w->b));
        break;
    case K_NUMBER: case K_CLOCK: {
        Channel *ch = &C[w->c];
        int n = w->kind == K_CLOCK ? 8 : w->e, s = w->kind == K_CLOCK ? 1 : w->d;
        uint8_t now[MAXT];
        if (w->kind == K_CLOCK) format_clock(ch->val, now); else format_num(ch->val, ch->dec, now, n);
        uint16_t col = stale ? PAL[C_GREY] : (w->kind == K_NUMBER && in_alarm(ch)) ? PAL[C_RED] : PAL[C_WHITE];
        int recolour = force || col != w->shown_col;
        for (int i = 0; i < n; i++)
            if (recolour || now[i] != w->text[i]) {
                draw_char(w->a - 6 * s * (n - i), w->b, now[i], s, col, bg_at(w->b));
                w->text[i] = now[i];
            }
        w->shown_col = col;
        w->shown_val = ch->val;
        break;
    }
    case K_BAR: {
        Channel *ch = &C[w->e];
        int32_t span = ch->bmax - ch->bmin, L = span > 0 ? (ch->val - ch->bmin) * w->c / span : 0;
        if (L < 0) L = 0;
        if (L > w->c) L = w->c;
        uint16_t col = stale ? PAL[C_GREY] : in_alarm(ch) ? PAL[C_RED] : PAL[C_GREEN];
        if (force || col != w->shown_col) {
            fill(w->a, w->b, (int)L, w->d, col);
            fill(w->a + (int)L, w->b, w->c - (int)L, w->d, PAL[C_NAVY]);
        } else if (L > w->s1) {
            fill(w->a + w->s1, w->b, (int)L - w->s1, w->d, col);
        } else if (L < w->s1) {
            fill(w->a + (int)L, w->b, w->s1 - (int)L, w->d, PAL[C_NAVY]);
        }
        w->s1 = (int16_t)L;
        w->shown_col = col;
        break;
    }
    case K_CHART: {
        if (force) { fill(w->a, w->b, w->c, w->d, PAL[C_BLACK]); w->s1 = 0; w->s2 = -1; break; }
        Channel *ch = &C[w->e];
        int32_t span = ch->bmax - ch->bmin;
        int y = w->d - 1 - (int)(span > 0 ? (ch->val - ch->bmin) * (w->d - 1) / span : 0);
        if (y < 0) y = 0;
        if (y >= w->d) y = w->d - 1;
        int last = w->s2 < 0 ? y : w->s2, lo = last < y ? last : y, hi = last < y ? y : last;
        uint16_t col = in_alarm(ch) ? PAL[C_RED] : PAL[C_SKY];
        bho_window(w->a + w->s1, w->b, 1, w->d);                       /* the new column */
        for (int r = 0; r < w->d; r++) bho_push(r >= lo && r <= hi ? col : PAL[C_BLACK]);
        int gx = w->s1 + 1, gw = w->c - gx < 3 ? w->c - gx : 3;        /* the moving gap ahead */
        fill(w->a + gx, w->b, gw, w->d, PAL[C_BLACK]);
        w->s2 = (int16_t)y;
        w->s1 = (int16_t)((w->s1 + 1) % w->c);
        break;
    }
    }
}

static void redraw_all(void) {
    fill(0, 0, 240, 240, BG);
    for (int i = 0; i < nw; i++) draw_widget(&W[i], 1);
}

static void update_status(void) {
    uint8_t mode = 0;
    if (stale) mode = 2;
    else for (int i = 0; i < nc; i++) if (in_alarm(&C[i])) mode = 1;
    if (mode == status_mode) return;
    status_mode = mode;
    for (int i = 0; i < nw; i++)            /* the status bar and everything on top of it */
        if (W[i].kind == K_STATUS || W[i].b < 20) draw_widget(&W[i], 1);
}

static void go_stale(void) {
    if (stale) return;
    stale = 1;
    for (int i = 0; i < nw; i++)
        if (W[i].kind == K_NUMBER || W[i].kind == K_BAR || W[i].kind == K_CLOCK) draw_widget(&W[i], 0);  /* grey out */
    update_status();
}

/* ---------------------------------------------------------------- public */
int bho_load_definition(const uint8_t *buf, int len) {
    sb = buf; sn = (len / 2) * 3; sp = 0; serr = 0;
    nc = (uint8_t)ue();
    if (nc > MAXC) return -1;
    for (int i = 0; i < nc; i++) {
        C[i].dec = (int8_t)ue(); C[i].pred = (int8_t)ue();
        C[i].lo = unzz(ue()); C[i].hi = unzz(ue()); C[i].bmin = unzz(ue()); C[i].bmax = unzz(ue());
        C[i].val = C[i].prev = 0;
    }
    nw = (uint8_t)ue();
    if (nw > MAXW) return -1;
    for (int i = 0; i < nw; i++) {
        Widget *w = &W[i];
        w->kind = (uint8_t)ue(); w->tlen = 0; w->shown_col = 1; w->s1 = 0; w->s2 = -1;
        w->a = (int16_t)ue(); w->b = (int16_t)ue(); w->c = (int16_t)ue();
        if (w->kind != K_CLOCK) w->d = (int16_t)ue();
        if (w->kind == K_LABEL) {
            w->tlen = (uint8_t)ue();
            for (int k = 0; k < w->tlen; k++) { int ch = ue(); if (k < MAXT) w->text[k] = (uint8_t)ch; }
            if (w->tlen > MAXT) w->tlen = MAXT;
        } else if (w->kind != K_STATUS && w->kind != K_CLOCK) {
            w->e = (int16_t)ue();
        }
        for (int k = 0; k < MAXT && w->kind != K_LABEL; k++) w->text[k] = 255;
    }
    stale = 1; have_key = 0; status_mode = 255; drawn = 0;
    return serr ? -1 : 0;
}

int bho_receive(const uint8_t *p, int len) {
#ifdef BHO_SECURE
    /* Sealed packet: [key flag + low 7 bits of the counter][nodes][body, values hidden][4- or 8-byte seal].
       Anything whose seal doesn't check is dropped WITHOUT freezing, so junk can't freeze the screen. */
    if (len < 2 + BHK_TAG) { rejected++; return BHO_BAD; }
    int key = p[0] >> 7, seq = p[0] & 127, nodes = p[1];
    if (2 + 2 * nodes + BHK_TAG != len) { rejected++; return BHO_BAD; }
    sb = p + 2; sn = nodes * 3; sp = 0; serr = 0;
    uint8_t tag[BHK_TAG];
    uint64_t ctr = 0;
    int found = 0;
    int clear_nodes = 0;
    if (key) {                                     /* keyframes carry the counter's high part (not hidden) */
        uint64_t hi = (uint64_t)(uint32_t)ue();
        clear_nodes = (sp + 2) / 3;
        ctr = (hi << 7) | (uint64_t)seq;
        if (!serr && (!have_ctr || ctr > last_ctr)) {
            bhk_tag(tag, BHK_TAG, KMAC, PANEL, ctr, p, len - BHK_TAG);
            found = same_tag(tag, p + len - BHK_TAG);
        }
    } else if (have_ctr) {                         /* updates: the next counter with these low bits */
        uint64_t base = last_ctr + 1;
        ctr = (base & ~(uint64_t)127) | (uint64_t)seq;
        if (ctr < base) ctr += 128;
        for (int k = 0; k < 4 && !found; k++, ctr += 128) {
            bhk_tag(tag, BHK_TAG, KMAC, PANEL, ctr, p, len - BHK_TAG);
            found = same_tag(tag, p + len - BHK_TAG);
        }
        ctr -= 128;
    }
    if (!found) { rejected++; return BHO_BAD; }    /* forged, tampered, replayed, or noise */
    int gap = have_ctr && ctr != last_ctr + 1;
    last_ctr = ctr; have_ctr = 1;
    if (!key && (!have_key || stale || gap)) { go_stale(); return BHO_GAP; }
    /* the seal checked out: now un-hide the values (ChaCha20, nonce = panel + counter) */
    int hidden = nodes - clear_nodes;
    if (hidden < 0) { rejected++; return BHO_BAD; }
    uint8_t nonce[12];
    for (int i = 0; i < 2 * hidden; i++) clear_body[i] = p[2 + 2 * clear_nodes + i];
    bhk_nonce(nonce, PANEL, ctr);
    bhk_chacha20(KENC, nonce, 0, clear_body, 2 * hidden);
    sb = clear_body; sn = hidden * 3; sp = 0; serr = 0;
#else
    if (len < 4) { go_stale(); return BHO_BAD; }
    uint16_t crc = (uint16_t)((p[len - 2] << 8) | p[len - 1]);
    if (crc16(p, len - 2) != crc) { go_stale(); return BHO_BAD; }
    int key = p[0] >> 7, seq = p[0] & 127, nodes = p[1];
    if (4 + 2 * nodes != len) { go_stale(); return BHO_BAD; }
    if (!key && (!have_key || stale || seq != expect)) { expect = (uint8_t)((seq + 1) & 127); go_stale(); return BHO_GAP; }
    expect = (uint8_t)((seq + 1) & 127);
    sb = p + 2; sn = nodes * 3; sp = 0; serr = 0;
#endif
    int32_t nv[MAXC];
    if (key) {
        for (int i = 0; i < nc; i++) nv[i] = unzz(ue());
    } else {
        for (int i = 0; i < nc; i++) nv[i] = C[i].pred ? 2 * C[i].val - C[i].prev : C[i].val;
        int idx = 0;
        for (;;) {
            idx += ue();
            if (serr || idx >= nc) break;
            nv[idx] += unzz(ue());
            idx++;
        }
    }
    if (serr) { go_stale(); return BHO_BAD; }
    for (int i = 0; i < nc; i++) { C[i].prev = key ? nv[i] : C[i].val; C[i].val = nv[i]; }
    if (stale) {                       /* back from a freeze */
        stale = 0; have_key = 1;
        if (!drawn) { status_mode = 255; redraw_all(); drawn = 1; }
        else                           /* labels and frames are still on screen: refresh the live parts only */
            for (int i = 0; i < nw; i++)
                if (W[i].kind == K_NUMBER || W[i].kind == K_BAR || W[i].kind == K_CLOCK) draw_widget(&W[i], 0);
        update_status();
        return BHO_OK;
    }
    for (int i = 0; i < nw; i++)
        if (W[i].kind == K_NUMBER || W[i].kind == K_BAR || W[i].kind == K_CHART || W[i].kind == K_CLOCK)
            draw_widget(&W[i], 0);
    update_status();
    return BHO_OK;
}

int bho_is_stale(void) { return stale; }
int bho_wants_keyframe(void) { return stale; }   /* a screen with a back channel asks for a refresh */
int bho_count(void) { return nw; }
int bho_shown(int i, int *channel) {     /* for testing: the value a number/clock widget shows */
    if (i < 0 || i >= nw || (W[i].kind != K_NUMBER && W[i].kind != K_CLOCK)) return -1;
    *channel = W[i].c;
    return (int)W[i].shown_val;
}
