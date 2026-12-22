// fake Arduino for testing the sketch on a PC
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#define HIGH 1
#define LOW 0
#define OUTPUT 1
enum { A0 = 14, A1, A2, A3, A4, A5 };
extern uint32_t g_ms; extern uint8_t g_pin[32]; extern int g_auto;
inline uint32_t millis() { return g_ms; }
inline uint32_t micros() { static uint32_t u = 0; u += 2001; if (g_auto) g_ms += 2; return u; }
inline void pinMode(int, int) {}
inline void digitalWrite(int p, int v) { g_pin[p] = (uint8_t)v; }
inline int analogRead(int) { return 517; }
struct FakeSerial {
    std::vector<uint8_t> in; size_t pos = 0; std::vector<uint8_t> out;
    void begin(long) {}
    int available() { return pos < in.size(); }
    int read() { return in[pos++]; }
    void write(uint8_t b) { out.push_back(b); }
    void write(const uint8_t *b, int n) { out.insert(out.end(), b, b + n); }
};
extern FakeSerial Serial;
