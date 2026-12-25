/* lib_decode.c - rebuild a picture from BH "star library" nodes. Every 8x8 block:
   STACK node (strength 5 bits | brightness 10 bits) [+ BUBBLE node (piece 15 bits)].
   pixel = brightness + strength * piece[pixel]. Times the rebuild. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: nodes lib gains W H [out]\n"); return 1; }
    FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long nb = ftell(f); rewind(f);
    uint8_t *raw = malloc(nb); fread(raw, 1, nb, f); fclose(f);
    int nn = nb / 2; uint16_t *nodes = malloc(nn * 2);
    for (int i = 0; i < nn; i++) nodes[i] = (raw[2 * i] << 8) | raw[2 * i + 1];
    int8_t *lib = malloc(32768 * 64); f = fopen(argv[2], "rb"); fread(lib, 1, 32768 * 64, f); fclose(f);
    float gains[32]; f = fopen(argv[3], "rb"); fread(gains, 4, 32, f); fclose(f);
    int W = atoi(argv[4]), H = atoi(argv[5]);
    uint8_t *img = malloc(W * H);
    struct timespec a, b; int reps = 200;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int r = 0; r < reps; r++) {
        int p = 0;
        for (int by = 0; by < H; by += 8)
            for (int bx = 0; bx < W; bx += 8) {
                uint16_t s = nodes[p++];
                int g = (s >> 10) & 31; float mean = (s & 1023) * 0.25f;
                if (!g) {
                    uint8_t v = (uint8_t)(mean + 0.5f);
                    for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) img[(by + y) * W + bx + x] = v;
                } else {
                    const int8_t *pc = lib + (nodes[p++] & 0x7FFF) * 64; float k = gains[g] / 127.0f;
                    for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) {
                        float v = mean + k * pc[y * 8 + x];
                        img[(by + y) * W + bx + x] = v < 0 ? 0 : v > 255 ? 255 : (uint8_t)(v + 0.5f);
                    }
                }
            }
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    printf("%.4f\n", ((b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6) / reps);
    if (argc > 6) { f = fopen(argv[6], "wb"); fwrite(img, 1, W * H, f); fclose(f); }
    return 0;
}
