#include <stdio.h>
#include <string.h>
#include "bhk.h"
/* reads cases: key(32) nonce(12) counter(4 LE) len(2 LE) data(len) expected(len) */
int main(void) {
    FILE *f = fopen("chacha_vectors.bin", "rb"); int ok = 0, bad = 0;
    unsigned char key[32], non[12], c4[4], l2[2], data[1200], want[1200];
    while (fread(key, 1, 32, f) == 32) {
        if (fread(non, 1, 12, f) != 12 || fread(c4, 1, 4, f) != 4 || fread(l2, 1, 2, f) != 2) break;
        int n = l2[0] | (l2[1] << 8);
        if (fread(data, 1, n, f) != (size_t)n || fread(want, 1, n, f) != (size_t)n) break;
        bhk_chacha20(key, non, c4[0] | (c4[1] << 8) | (c4[2] << 16) | ((unsigned)c4[3] << 24), data, n);
        if (memcmp(data, want, n)) bad++; else ok++;
    }
    printf("ChaCha20 in C vs OpenSSL: %d match, %d differ\n", ok, bad);
    return bad != 0;
}
