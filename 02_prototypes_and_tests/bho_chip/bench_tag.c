#include <stdio.h>
#include <time.h>
#include "bhk.h"
int main(void) {
    uint8_t key[16] = {0}, pkt[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, tag[4];
    clock_t c0 = clock();
    for (int i = 0; i < 1000000; i++) { pkt[0] = (uint8_t)i; bhk_tag(tag, key, 1, (uint64_t)i, pkt, 12); }
    printf("seal check on PC: %.3f microseconds per packet (%u)\n", (double)(clock() - c0) / CLOCKS_PER_SEC, tag[0]);
    return 0;
}
