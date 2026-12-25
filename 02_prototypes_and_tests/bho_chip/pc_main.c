/*
 * pc_main.c - test bench on a PC for bho_chip.c.
 * Plays the packets, acts as the "screen" (a 240x240 picture in memory), counts every pixel
 * pushed, and checks after every packet that no number on screen is wrong (it must equal the
 * real value, or be greyed out as stale).
 *   ./bho_pc def.bin stream.bin truth.bin [frames.rgb] [snapshot_prefix]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "bho_chip.h"

#define SW 240
#define SH 240
#define NCH 7
static uint16_t fb[SW * SH];
static int wx, wy, ww, wh, cx, cy;
static long long pushed, windows;

void bho_window(int x, int y, int w, int h) { windows++; wx = x; wy = y; ww = w; wh = h; cx = cy = 0; }
void bho_push(uint16_t c) {
    int x = wx + cx, y = wy + cy;
    if (x >= 0 && x < SW && y >= 0 && y < SH) fb[y * SW + x] = c;
    pushed++;
    if (++cx >= ww) { cx = 0; cy++; }
}

static unsigned char *slurp(const char *path, long *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); *n = ftell(f); rewind(f);
    unsigned char *b = malloc(*n);
    if (fread(b, 1, *n, f) != (size_t)*n) exit(1);
    fclose(f);
    return b;
}

static void save_ppm(const char *path) {
    FILE *f = fopen(path, "wb");
    fprintf(f, "P6 %d %d 255\n", SW, SH);
    for (int i = 0; i < SW * SH; i++) {
        uint16_t c = fb[i];
        unsigned char rgb[3] = {(unsigned char)(((c >> 11) & 31) * 255 / 31), (unsigned char)(((c >> 5) & 63) * 255 / 63),
                                (unsigned char)((c & 31) * 255 / 31)};
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);
}

int main(int argc, char **argv) {
    long nd, ns, nt;
    unsigned char *def = slurp(argv[1], &nd), *st = slurp(argv[2], &ns);
    int *truth = (int *)slurp(argv[3], &nt);
    FILE *frames = argc > 4 && strcmp(argv[4], "-") ? fopen(argv[4], "wb") : NULL;
    const char *snap = argc > 5 ? argv[5] : NULL;
    if (bho_load_definition(def, (int)nd)) { printf("definition error\n"); return 1; }
#ifdef BHO_SECURE
    { uint8_t k[32]; for (int i = 0; i < 32; i++) k[i] = (uint8_t)(0xA0 + i); bho_set_key(k, 1); }
#endif
    long pos = 0;
    int packets = 0, bad = 0, gaps = 0, wrong = 0, stale_steps = 0, checks = 0, saved_stale = 0, saved = 0;
    long long bytes = 0, px_key = 0, px_upd = 0, n_key = 0, n_upd = 0, px_max = 0;
    double t_cpu = 0;
    while (pos + 4 <= ns) {
        int t = st[pos] | (st[pos + 1] << 8), len = st[pos + 2] | (st[pos + 3] << 8);
        const unsigned char *p = st + pos + 4;
        pos += 4 + len;
        long long before = pushed + windows * 6;   /* 11 command bytes ~ 6 pixels of SPI time */
        clock_t c0 = clock();
        int r = bho_receive(p, len);
        t_cpu += (double)(clock() - c0) / CLOCKS_PER_SEC;
        long long px = pushed + windows * 6 - before;
        packets++; bytes += len;
        if (r == BHO_BAD) bad++;
        if (r == BHO_GAP) gaps++;
        if (r == BHO_OK) {
            if (p[0] >> 7) { px_key += px; n_key++; } else { px_upd += px; n_upd++; }
            if (px > px_max && !(p[0] >> 7)) px_max = px;
        }
        int next_t = pos + 4 <= ns ? (st[pos] | (st[pos + 1] << 8)) : -1;
        if (next_t != t && bho_is_stale()) stale_steps++;   /* frozen at the end of this time step */
        for (int i = 0; r == BHO_OK && i < bho_count(); i++) {   /* never-wrong check after every accepted packet */
            int ch, v = bho_shown(i, &ch);
            if (v == -1 && ch < 0) continue;
            if (ch < 0 || ch >= NCH || bho_is_stale()) continue;
            if (bho_shown(i, &ch) == -1) continue;
            checks++;
            if (v != truth[t * NCH + ch]) wrong++;
        }
        if (frames) {
            for (int i = 0; i < SW * SH; i++) {
                uint16_t c = fb[i];
                unsigned char rgb[3] = {(unsigned char)(((c >> 11) & 31) * 255 / 31),
                                        (unsigned char)(((c >> 5) & 63) * 255 / 63), (unsigned char)((c & 31) * 255 / 31)};
                fwrite(rgb, 1, 3, frames);
            }
        }
        if (snap) {
            char path[256];
            if (t == 200 && !saved) { snprintf(path, sizeof path, "%s_normal.ppm", snap); save_ppm(path); saved = 1; }
            if (t == 365) { snprintf(path, sizeof path, "%s_alarm.ppm", snap); save_ppm(path); }
            if (bho_is_stale() && !saved_stale && t > 100) { snprintf(path, sizeof path, "%s_stale.ppm", snap); save_ppm(path); saved_stale = 1; }
        }
    }
    if (frames) fclose(frames);
    printf("packets %d, bytes %lld (%.1f B/packet), rejected (bad CRC or seal) %d, sequence gaps %d\n", packets, bytes,
           (double)bytes / packets, bad, gaps);
    printf("pixels pushed: keyframe/full redraw avg %.0f; normal update avg %.0f, max %lld (full screen = %d)\n",
           n_key ? (double)px_key / n_key : 0.0, n_upd ? (double)px_upd / n_upd : 0.0, px_max, SW * SH);
    printf("time steps ending frozen (stale) %d of 600; numbers checked %d; WRONG NUMBERS SHOWN %d\n", stale_steps, checks, wrong);
#ifdef BHO_SECURE
    printf("packets dropped for a bad seal: %u\n", (unsigned)bho_rejected());
#endif
    printf("PC time per packet (decode + draw into memory): %.2f microseconds\n", t_cpu / packets * 1e6);
    return 0;
}
