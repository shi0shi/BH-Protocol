/*
 * bhk_counter.h - BHK's restart-safe counter (Nov 15, 2026). A counter must NEVER be used twice
 * with the same key (an old packet could be replayed, and ChaCha20 would reuse its keystream).
 *
 * Shio's rule: save every 93, jump 93 on restart.
 * How: the chip keeps a "high mark" H in permanent memory (EEPROM). Numbers below H may already be used.
 *   - start-up: read H, start counting at H, and save H + 93 BEFORE sending anything.
 *   - sending:  use the counter, add 1; when it reaches the saved mark, save mark + 93 first.
 * A power cut at any moment, even halfway through a save, can only SKIP numbers, never reuse one:
 * a half-written save fails its check byte and the chip falls back to the last good mark, which is
 * still above every number it actually used.
 *
 * Wear: EEPROM cells last ~100,000 writes. Saving every 93 packets at 4 packets/s would wear one spot out
 * in about a month, so saves rotate through BHK_SLOTS spots (wear leveling): 64 spots = ~5 years.
 *
 * Storage is passed in as two small functions, so the same code runs on the Uno (EEPROM.read/update)
 * and in the PC test (test_counter.c, which pulls the plug at random moments).
 */
#ifndef BHK_COUNTER_H
#define BHK_COUNTER_H
#include <stdint.h>

#define BHK_JUMP 93            /* Shio's number: 3 x 31 */
#define BHK_SLOTS 64           /* spots to rotate through; each uses 8 bytes (6 mark + 1 sequence + 1 check) */

typedef uint8_t (*bhk_rd)(uint16_t addr);
typedef void (*bhk_wr)(uint16_t addr, uint8_t v);

typedef struct { uint64_t next, mark; uint8_t slot, seq; bhk_rd rd; bhk_wr wr; } BhkCounter;

static uint8_t bhk_ck(const uint8_t *b) {          /* check byte: catches a half-written slot */
    uint8_t c = 0x5A;
    for (uint8_t i = 0; i < 7; i++) c = (uint8_t)((c << 1 | c >> 7) ^ b[i]);
    return c;
}

static void bhk_save(BhkCounter *k, uint64_t mark) {
    uint8_t b[8];
    k->slot = (uint8_t)((k->slot + 1) % BHK_SLOTS);
    k->seq++;
    for (uint8_t i = 0; i < 6; i++) b[i] = (uint8_t)(mark >> (8 * (5 - i)));
    b[6] = k->seq;
    b[7] = bhk_ck(b);
    for (uint8_t i = 0; i < 8; i++) k->wr((uint16_t)(k->slot * 8 + i), b[i]);
    k->mark = mark;
}

/* start-up: find the newest good slot, then reserve the next 93 before anything is sent */
static void bhk_counter_start(BhkCounter *k, bhk_rd rd, bhk_wr wr) {
    k->rd = rd; k->wr = wr;
    uint64_t best = 0; int best_slot = -1; uint8_t best_seq = 0;
    for (uint8_t s = 0; s < BHK_SLOTS; s++) {
        uint8_t b[8];
        for (uint8_t i = 0; i < 8; i++) b[i] = rd((uint16_t)(s * 8 + i));
        if (bhk_ck(b) != b[7]) continue;
        uint64_t m = 0;
        for (uint8_t i = 0; i < 6; i++) m = m << 8 | b[i];
        if (best_slot < 0 || m > best) { best = m; best_slot = s; best_seq = b[6]; }
    }
    k->slot = best_slot < 0 ? (uint8_t)(BHK_SLOTS - 1) : (uint8_t)best_slot;
    k->seq = best_seq;
    k->next = best;
    bhk_save(k, best + BHK_JUMP);
}

/* the counter for the next packet (never repeats, even across power cuts) */
static uint64_t bhk_counter_take(BhkCounter *k) {
    if (k->next >= k->mark) bhk_save(k, k->mark + BHK_JUMP);
    return k->next++;
}
#endif
