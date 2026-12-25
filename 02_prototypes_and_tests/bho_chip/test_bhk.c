/* Checks bhk_blake2s against test cases made by Python's hashlib.blake2s. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bhk.h"
int main(void) {
    FILE *f = fopen("bhk_vectors.bin", "rb");
    int ok = 0, bad = 0;
    unsigned char hdr[4];
    while (fread(hdr, 1, 4, f) == 4) {
        int kl = hdr[0], ol = hdr[1], ml = hdr[2] | (hdr[3] << 8);
        unsigned char key[32], msg[2048], want[32], got[32];
        if (fread(key, 1, kl, f) != (size_t)kl || fread(msg, 1, ml, f) != (size_t)ml || fread(want, 1, ol, f) != (size_t)ol) break;
        int split = ml / 3;
        bhk_blake2s(got, ol, key, kl, msg, split, msg + split, ml - split);
        if (memcmp(got, want, ol)) bad++; else ok++;
    }
    printf("BLAKE2s check against Python: %d match, %d differ\n", ok, bad);
    return bad != 0;
}
