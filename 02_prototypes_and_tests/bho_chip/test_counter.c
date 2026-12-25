/* test_counter.c - pulls the plug on bhk_counter.h at random moments, including halfway through a save,
 * and checks that no counter number is ever used twice.  Build: cc -O2 -o test_counter test_counter.c */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bhk_counter.h"

static uint8_t eeprom[1024];
static uint32_t writes[1024];
static long budget;                       /* bytes the chip may still write before the plug is pulled */
static int dead;

static uint8_t rd(uint16_t a) { return eeprom[a]; }
static void wr(uint16_t a, uint8_t v) {
    if (dead) return;
    if (budget-- <= 0) { dead = 1; return; }    /* power gone: this byte and everything after are lost */
    eeprom[a] = v; writes[a]++;
}

static uint64_t rnd64(void) { return ((uint64_t)rand() << 31) ^ (uint64_t)rand(); }

int main(void) {
    srand(93);
    memset(eeprom, 0xFF, sizeof eeprom);                      /* a fresh Uno EEPROM reads 0xFF */
    static uint8_t used[2000000 / 8 + 1];
    uint64_t total = 0, reused = 0, skipped = 0, restarts = 0, highest = 0;
    while (total < 1000000) {
        BhkCounter k;
        dead = 0;
        budget = (long)(rnd64() % 400);                       /* the plug may be pulled mid-save (after 0-399 bytes) */
        bhk_counter_start(&k, rd, wr);
        restarts++;
        while (!dead && total < 1000000) {
            uint64_t c = bhk_counter_take(&k);
            if (dead) break;                                   /* power died during the save: nothing sent */
            if (rnd64() % 3000 == 0) dead = 1;                  /* ...or between two packets */
            if (c >= 2000000) { puts("counter ran past the test range"); return 1; }
            if (used[c / 8] >> (c % 8) & 1) reused++;
            used[c / 8] |= (uint8_t)(1 << (c % 8));
            if (c + 1 > highest) highest = c + 1;
            total++;
            if (dead) break;
        }
    }
    for (uint64_t c = 0; c < highest; c++) if (!(used[c / 8] >> (c % 8) & 1)) skipped++;
    uint32_t maxw = 0;
    for (int a = 0; a < BHK_SLOTS * 8; a++) if (writes[a] > maxw) maxw = writes[a];
    printf("packets sent %llu, restarts (random power cuts, some mid-save) %llu\n",
           (unsigned long long)total, (unsigned long long)restarts);
    printf("COUNTER NUMBERS USED TWICE: %llu\n", (unsigned long long)reused);
    printf("numbers skipped (harmless) %llu of %llu (%.1f%%)\n", (unsigned long long)skipped,
           (unsigned long long)highest, 100.0 * skipped / highest);
    printf("most writes to any one EEPROM byte: %u (rated ~100,000)\n", maxw);
    /* wear estimate at 4 packets/s, 24 h a day, no restarts */
    double saves_per_day = 4.0 * 86400 / BHK_JUMP, per_cell = saves_per_day / BHK_SLOTS;
    printf("at 4 packets/s nonstop: %.0f saves a day, %.0f per EEPROM spot -> about %.1f years to 100,000\n",
           saves_per_day, per_cell, 100000.0 / per_cell / 365);
    return reused ? 1 : 0;
}
