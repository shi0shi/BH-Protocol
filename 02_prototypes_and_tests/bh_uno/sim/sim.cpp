#include "Arduino.h"
uint32_t g_ms = 0; uint8_t g_pin[32]; FakeSerial Serial; int g_auto = 1;
#include "../bh_uno/bh_uno.ino"
#include <string>
static char seg2ch(uint8_t s) {
    const char *map = "0123456789"; const uint8_t F[10] = {0x3F,0x06,0x5B,0x4F,0x66,0x6D,0x7D,0x07,0x7F,0x6F};
    s &= 0x7F;
    for (int i = 0; i < 10; i++) if (F[i] == s) return map[i];
    if (s == 0) return ' '; if (s == 0x40) return '-'; if (s == 0x38) return 'L'; if (s == 0x76) return 'H'; if (s == 0x7C) return 'b';
    return '?';
}
static std::string show() { std::string r; for (int i = 0; i < 4; i++) { r += seg2ch(screen[i]); if (screen[i] & 0x80) r += '.'; } return r; }
int main() {
    FILE *f = fopen("stream.bin", "rb"); std::vector<uint8_t> all; int b; while ((b = fgetc(f)) != EOF) all.push_back((uint8_t)b);
    FILE *t = fopen("times.txt", "r"); std::vector<std::pair<uint32_t,size_t>> ev; unsigned ms; size_t end;
    while (fscanf(t, "%u %zu", &ms, &end) == 2) ev.push_back({ms, end});
    setup(); g_auto = 0;
    size_t k = 0; std::string lastline;
    for (g_ms = 2000; g_ms < 2000 + 26000; g_ms += 50) {
        while (k < ev.size() && ev[k].first + 2000 <= g_ms) { Serial.in.assign(all.begin(), all.begin() + ev[k].second); k++; }
        for (int i = 0; i < 40; i++) loop();
        if ((g_ms - 2000) % 1000 == 0 || ((g_ms - 2000) % 400 < 50 && g_ms > 9500 && g_ms < 16500)) {
            char line[128];
            snprintf(line, sizeof line, "t=%5.1fs  display [%-5s]  green %d yellow %d red %d", (g_ms - 2000) / 1000.0, show().c_str(),
                     g_pin[A0], g_pin[A1], g_pin[A2]);
            if (line != lastline) { puts(line); lastline = line; }
        }
    }
    int asks = 0; for (uint8_t x : Serial.out) if (x == 'K') asks++;
    printf("Uno asked for a keyframe %d times; sent %zu bytes back (sound levels)\n", asks, Serial.out.size());
}
