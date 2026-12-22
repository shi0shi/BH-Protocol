/* test_mini.c - runs bh_mini.h on the PC against the sender's scripted stream.
 * Build: cc -O2 -o test_mini test_mini.c && python3 bh_uno_sender.py --selftest && ./test_mini */
#include <stdio.h>
#include <string.h>
#include "bh_uno/bh_mini.h"

int main(void) {
    FILE *f = fopen("test_stream.bin", "rb"), *e = fopen("test_expect.txt", "r");
    if (!f || !e) { puts("run: python3 bh_uno_sender.py --selftest"); return 1; }
    BhParser p = {0}; BhState st = {0};
    int b, good = 0, damaged = 0, accepted = 0, rejected = 0, wrong = 0, mismatch = 0;
    char line[64];
    while ((b = fgetc(f)) != EOF) {
        uint8_t r = bh_feed(&p, (uint8_t)b);
        if (r == 2) { damaged++; continue; }
        if (r != 1) continue;
        good++;
        int tick, o2; char want[16];
        if (!fgets(line, sizeof line, e) || sscanf(line, "%d %d %15s", &tick, &o2, want) != 3) { puts("expect file short"); return 1; }
        uint8_t ok = bh_apply(&st, p.buf);
        if (ok) {
            accepted++;
            if (st.last[0] != o2 || st.last[1] != tick) wrong++;
        } else rejected++;
        if ((ok != 0) != (strcmp(want, "ACCEPT") == 0)) mismatch++;
    }
    printf("frames with good CRC %d, damaged %d; accepted %d, held back (missing packet before them) %d\n",
           good, damaged, accepted, rejected);
    printf("WRONG VALUES ACCEPTED: %d; accept/reject different from expected: %d\n", wrong, mismatch);
    int32_t lo, hi;
    bh_range(209, 5000, 2, &lo, &hi);
    printf("range after 5 s with no news, last 20.9%%, max 0.2%%/s: %d.%d .. %d.%d\n", lo / 10, lo % 10, hi / 10, hi % 10);
    uint8_t fr[24];
    int n = bh_frame_one(fr, 3, 517);
    printf("upstream frame for sound level 517: %d bytes:", n);
    for (int i = 0; i < n; i++) printf(" %02X", fr[i]);
    printf("\n");
    return wrong || mismatch;
}
