/*
 * bhk.c - BHK, the BH seal: keyed BLAKE2s (RFC 7693) for tiny chips.
 * BLAKE2s is built for 32-bit microcontrollers and has a keyed mode that works as a
 * message seal (MAC). No malloc, no C library.
 */
#include <stdint.h>
#include "bhk.h"

static const uint32_t IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                               0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
static const uint8_t SIGMA[10][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0}};

#define ROTR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define G(a, b, c, d, x, y)                                  \
    do {                                                     \
        a = a + b + (x); d = ROTR(d ^ a, 16);                \
        c = c + d;       b = ROTR(b ^ c, 12);                \
        a = a + b + (y); d = ROTR(d ^ a, 8);                 \
        c = c + d;       b = ROTR(b ^ c, 7);                 \
    } while (0)

static void compress(uint32_t h[8], const uint8_t blk[64], uint32_t t, int last) {
    uint32_t m[16], v[16];
    for (int i = 0; i < 16; i++)
        m[i] = (uint32_t)blk[4 * i] | ((uint32_t)blk[4 * i + 1] << 8) | ((uint32_t)blk[4 * i + 2] << 16) |
               ((uint32_t)blk[4 * i + 3] << 24);
    for (int i = 0; i < 8; i++) { v[i] = h[i]; v[i + 8] = IV[i]; }
    v[12] ^= t;                       /* messages here are far below 4 GB: high counter word stays 0 */
    if (last) v[14] = ~v[14];
    for (int r = 0; r < 10; r++) {
        const uint8_t *s = SIGMA[r];
        G(v[0], v[4], v[8], v[12], m[s[0]], m[s[1]]);
        G(v[1], v[5], v[9], v[13], m[s[2]], m[s[3]]);
        G(v[2], v[6], v[10], v[14], m[s[4]], m[s[5]]);
        G(v[3], v[7], v[11], v[15], m[s[6]], m[s[7]]);
        G(v[0], v[5], v[10], v[15], m[s[8]], m[s[9]]);
        G(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
        G(v[2], v[7], v[8], v[13], m[s[12]], m[s[13]]);
        G(v[3], v[4], v[9], v[14], m[s[14]], m[s[15]]);
    }
    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}

/* Keyed BLAKE2s over the joined pieces a + b (either may be empty). outlen 1..32, keylen 1..32. */
void bhk_blake2s(uint8_t *out, int outlen, const uint8_t *key, int keylen,
                 const uint8_t *a, int alen, const uint8_t *b, int blen) {
    uint32_t h[8], t = 0;
    uint8_t blk[64];
    for (int i = 0; i < 8; i++) h[i] = IV[i];
    h[0] ^= 0x01010000u ^ ((uint32_t)keylen << 8) ^ (uint32_t)outlen;
    int total = 64 + alen + blen, pos = 0;          /* the key, padded to one block, comes first */
    while (pos < total) {
        int n = total - pos > 64 ? 64 : total - pos;
        for (int i = 0; i < 64; i++) {
            int k = pos + i;
            uint8_t byte = 0;
            if (i < n) {
                if (k < 64) byte = k < keylen ? key[k] : 0;
                else if (k - 64 < alen) byte = a[k - 64];
                else byte = b[k - 64 - alen];
            }
            blk[i] = byte;
        }
        t += (uint32_t)n;
        pos += n;
        compress(h, blk, t, pos >= total);
    }
    for (int i = 0; i < outlen; i++) out[i] = (uint8_t)(h[i / 4] >> (8 * (i % 4)));
}

/* ---- BHK v2: 256-bit master key, separate seal and encryption keys, ChaCha20, 4- or 8-byte seal ---- */

/* Two working keys from one 256-bit master key (keyed BLAKE2s used as a key-derivation function). */
void bhk_derive(const uint8_t master[32], uint8_t kmac[32], uint8_t kenc[32]) {
    static const uint8_t lm[8] = {'B', 'H', 'K', '2', ' ', 'm', 'a', 'c'};
    static const uint8_t le[8] = {'B', 'H', 'K', '2', ' ', 'e', 'n', 'c'};
    bhk_blake2s(kmac, 32, master, 32, lm, 8, 0, 0);
    bhk_blake2s(kenc, 32, master, 32, le, 8, 0, 0);
}

/* The seal: BLAKE2s(kmac, "BHK2" | panel | 48-bit counter | packet as sent). taglen = 4 or 8. */
void bhk_tag(uint8_t *out, int taglen, const uint8_t kmac[32], uint8_t panel, uint64_t counter,
             const uint8_t *pkt, int len) {
    uint8_t pre[11] = {'B', 'H', 'K', '2', panel};
    for (int i = 0; i < 6; i++) pre[5 + i] = (uint8_t)(counter >> (8 * (5 - i)));
    bhk_blake2s(out, taglen, kmac, 32, pre, 11, pkt, len);
}

/* ChaCha20 (RFC 8439): XOR buf with the keystream for (kenc, panel, counter). Same call hides and shows. */
#define QR(a, b, c, d)                                   \
    do {                                                 \
        a += b; d ^= a; d = (d << 16) | (d >> 16);       \
        c += d; b ^= c; b = (b << 12) | (b >> 20);       \
        a += b; d ^= a; d = (d << 8) | (d >> 24);        \
        c += d; b ^= c; b = (b << 7) | (b >> 25);        \
    } while (0)

static uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

void bhk_chacha20(const uint8_t key[32], const uint8_t nonce[12], uint32_t block, uint8_t *buf, int len) {
    uint32_t st[16], x[16];
    st[0] = 0x61707865u; st[1] = 0x3320646eu; st[2] = 0x79622d32u; st[3] = 0x6b206574u;
    for (int i = 0; i < 8; i++) st[4 + i] = le32(key + 4 * i);
    for (int i = 0; i < 3; i++) st[13 + i] = le32(nonce + 4 * i);
    for (int pos = 0; pos < len; pos += 64, block++) {
        st[12] = block;
        for (int i = 0; i < 16; i++) x[i] = st[i];
        for (int r = 0; r < 10; r++) {
            QR(x[0], x[4], x[8], x[12]); QR(x[1], x[5], x[9], x[13]);
            QR(x[2], x[6], x[10], x[14]); QR(x[3], x[7], x[11], x[15]);
            QR(x[0], x[5], x[10], x[15]); QR(x[1], x[6], x[11], x[12]);
            QR(x[2], x[7], x[8], x[13]); QR(x[3], x[4], x[9], x[14]);
        }
        for (int i = 0; i < 64 && pos + i < len; i++) {
            uint32_t w = x[i / 4] + st[i / 4];
            buf[pos + i] ^= (uint8_t)(w >> (8 * (i % 4)));
        }
    }
}

void bhk_nonce(uint8_t nonce[12], uint8_t panel, uint64_t counter) {
    nonce[0] = panel;
    for (int i = 1; i < 6; i++) nonce[i] = 0;
    for (int i = 0; i < 6; i++) nonce[6 + i] = (uint8_t)(counter >> (8 * (5 - i)));
}
