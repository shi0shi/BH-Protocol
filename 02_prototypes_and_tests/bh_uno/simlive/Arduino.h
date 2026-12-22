// live stand-in for the Arduino core: real time, Serial = a pseudo-terminal (test only)
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>
#include <fcntl.h>
#include <chrono>
#include <vector>
#define HIGH 1
#define LOW 0
#define OUTPUT 1
#define A0 14
#define A1 15
#define A2 16
#define A3 17
#define A4 18
extern uint8_t g_pin[32]; extern int g_fd;
static inline uint32_t millis() { using namespace std::chrono; return (uint32_t)duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count(); }
static inline uint32_t micros() { using namespace std::chrono; return (uint32_t)duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count(); }
static inline void pinMode(int, int) {}
static inline void digitalWrite(int p, int v) { g_pin[p] = v; }
static inline int analogRead(int) { return 300; }
struct LiveSerial {
    std::vector<uint8_t> buf; size_t pos = 0;
    void begin(long) {}
    void pump() { uint8_t tmp[256]; ssize_t n = ::read(g_fd, tmp, sizeof tmp); if (n > 0) buf.insert(buf.end(), tmp, tmp + n); }
    int available() { if (pos >= buf.size()) { buf.clear(); pos = 0; pump(); } return (int)(buf.size() - pos); }
    int read() { return buf[pos++]; }
    void write(uint8_t b) { ::write(g_fd, &b, 1); }
    void write(const uint8_t *b, int n) { ::write(g_fd, b, n); }
};
extern LiveSerial Serial;
