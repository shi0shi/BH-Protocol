#include "Arduino.h"
uint8_t g_pin[32]; int g_fd; LiveSerial Serial;
#include "../bh_uno/bh_uno.ino"
#include <string>
#include <stdlib.h>
static char seg2ch(uint8_t s) {
    const uint8_t F[10] = {0x3F,0x06,0x5B,0x4F,0x66,0x6D,0x7D,0x07,0x7F,0x6F}; s &= 0x7F;
    for (int i = 0; i < 10; i++) if (F[i] == s) return '0' + i;
    if (s == 0) return ' '; if (s == 0x40) return '-'; if (s == 0x38) return 'L'; if (s == 0x76) return 'H'; if (s == 0x7C) return 'b';
    return '?';
}
int main(int argc, char **argv) {
    g_fd = open(argv[1], O_RDWR | O_NOCTTY | O_NONBLOCK);
    int secs = atoi(argv[2]);
    uint32_t t0 = millis(); setup();
    std::string last;
    while (millis() - t0 < (uint32_t)secs * 1000) {
        loop();
        std::string s; for (int i = 0; i < 4; i++) s += seg2ch(screen[i]);
        if (s != last) { printf("%6.2fs display [%s]\n", (millis() - t0) / 1000.0, s.c_str()); fflush(stdout); last = s; }
        usleep(200);
    }
}
