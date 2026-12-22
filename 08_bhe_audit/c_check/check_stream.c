/* check_stream.c - feeds a BHO telemetry stream through the Uno's decoder (bh_mini8.h) and prints every
   accepted packet's 8 values, so Python can compare them with the truth. Build: cc -O2 -o check_stream check_stream.c */
#include <stdio.h>
#ifndef BH_HDR
#define BH_HDR "bh_mini8.h"
#endif
#include BH_HDR
int main(int argc, char **argv) {
    FILE *f = fopen(argc > 1 ? argv[1] : "stream.bin", "rb");
    if (!f) return 1;
    BhParser p = {0}; BhState st = {0};
    int b, damaged = 0, held = 0;
    while ((b = fgetc(f)) != EOF) {
        uint8_t r = bh_feed(&p, (uint8_t)b);
        if (r == 2) { damaged++; continue; }
        if (r != 1) continue;
        if (!bh_apply(&st, p.buf)) { held++; printf("HELD\n"); continue; }
        for (int c = 0; c < BH_NCH; c++) printf("%ld%c", (long)st.last[c], c + 1 < BH_NCH ? ' ' : '\n');
    }
    fprintf(stderr, "damaged %d held %d\n", damaged, held);
    return 0;
}
