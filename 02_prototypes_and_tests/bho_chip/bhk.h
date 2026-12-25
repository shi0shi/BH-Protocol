#ifndef BHK_H
#define BHK_H
#include <stdint.h>

#ifndef BHK_TAG
#define BHK_TAG 4   /* seal length in bytes: 4 (like LoRaWAN) or 8 (life-critical screens) */
#endif

void bhk_blake2s(uint8_t *out, int outlen, const uint8_t *key, int keylen,
                 const uint8_t *a, int alen, const uint8_t *b, int blen);
void bhk_derive(const uint8_t master[32], uint8_t kmac[32], uint8_t kenc[32]);
void bhk_tag(uint8_t *out, int taglen, const uint8_t kmac[32], uint8_t panel, uint64_t counter,
             const uint8_t *pkt, int len);
void bhk_chacha20(const uint8_t key[32], const uint8_t nonce[12], uint32_t block, uint8_t *buf, int len);
void bhk_nonce(uint8_t nonce[12], uint8_t panel, uint64_t counter);

#endif
