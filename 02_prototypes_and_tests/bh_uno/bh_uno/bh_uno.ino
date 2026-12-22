/*
 * bh_uno.ino - Black Hole (BH) on an Arduino Uno: a never-wrong oxygen display.
 *
 * The PC (bh_uno_sender.py) sends BH packets over the USB cable, 4 a second.
 * The Uno decodes them and shows oxygen on the 4-digit display (3461BS):
 *   GREEN LED  fresh value, shown steady, e.g. "20.9"
 *   YELLOW LED no trusted fresh value (packet lost, damaged, or link cut). Instead of a blank or an
 *              old number, it shows the range the truth is GUARANTEED to be in, alternating
 *              "L20.5" (lowest it could be) and "H21.3" (highest), widening every second.
 *   RED LED    oxygen is below 19.5%, or MIGHT be (the low end of the range is below 19.5%) + beeps
 * When a packet goes missing the Uno asks the PC for a keyframe right away (back channel).
 * It also reads the sound sensor and sends the noise level back to the PC as BH packets.
 *
 * Wiring: see WIRING.txt. Board: Arduino Uno R3 (CH340). Upload with the Arduino IDE.
 */
#include "bh_mini.h"

/* ---- settings ---- */
#define COMMON_ANODE 1          /* 3461BS = common anode -> 1. A ...AS display (common cathode) -> 0 */
#define ALARM_TENTHS 195        /* 19.5 % oxygen */
#define RATE_TENTHS_PER_S 2     /* fastest oxygen can change: 0.2 % per second (the promise for the range) */
#define STALE_MS 700            /* no good packet for this long = not fresh any more */
#define SEND_SOUND 1            /* 1 = send a link report (sound level, packets heard OK, damaged) to the PC */
#define BAUD 38400              /* must match bh_uno_sender.py; 115200 is too fast for the Uno to HEAR reliably */
#define WIRES10 1               /* 1 = the 10-wire build (display only: digits 1, 2, 4; no dot, LEDs or buzzer)
                                   0 = the full build in wiring_0..4 (all 4 digits, dot, LEDs, buzzer) */

const uint8_t SEG[8] = { 2, 3, 4, 5, 6, 7, 8, 9 };   /* a b c d e f g dp (straight wires) */
const uint8_t DIG[4] = { 10, 11, 12, 13 };           /* digit 1..4, each through a 220 ohm resistor */
const uint8_t LED_GREEN = A0, LED_YELLOW = A1, LED_RED = A2, BUZZER = A3, SOUND = A4;

/* segment patterns, bits = a b c d e f g (bit 0 = a) */
const uint8_t FONT[10] = { 0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F };
#define CH_BLANK 0x00
#define CH_DASH 0x40
#define CH_L 0x38
#define CH_H 0x76
#define CH_B 0x7C
#define DP 0x80

uint8_t screen[4];
BhParser parser;
BhState st;
uint32_t lastGood = 0, lastAsk = 0, lastSound = 0;
uint8_t gapPending = 1, upSeq = 0;
int32_t heardOk = 0, heardBad = 0;

void showTenths(int32_t v, uint8_t prefix) {   /* prefix = CH_L / CH_H / CH_BLANK */
    if (v < 0) v = 0;
    if (v > 999) v = 999;
#if WIRES10
    /* digits 1, 2 and 4 are wired: 20.9 shows as "20 9" (the gap is where the dot would be) */
    (void)prefix;
    screen[0] = v >= 100 ? FONT[v / 100] : CH_BLANK;
    screen[1] = FONT[(v / 10) % 10];
    screen[2] = CH_BLANK;
    screen[3] = FONT[v % 10];
#else
    screen[0] = prefix;
    screen[1] = v >= 100 ? FONT[v / 100] : CH_BLANK;
    screen[2] = FONT[(v / 10) % 10] | DP;
    screen[3] = FONT[v % 10];
#endif
}
void showLetter(uint8_t c) { screen[0] = c; screen[1] = screen[2] = screen[3] = CH_BLANK; }
void blankAll() { for (uint8_t i = 0; i < 4; i++) screen[i] = CH_BLANK; }

void refreshDigit() {                           /* light one digit at a time, fast enough to look steady */
    static uint8_t d = 0;
    static uint32_t t = 0;
    if (micros() - t < 2000) return;
    t = micros();
    for (uint8_t i = 0; i < 4; i++) digitalWrite(DIG[i], COMMON_ANODE ? LOW : HIGH);   /* all off */
    d = (d + 1) & 3;
    for (uint8_t s = 0; s < 8; s++) {
        uint8_t on = (screen[d] >> s) & 1;
        digitalWrite(SEG[s], COMMON_ANODE ? !on : on);
    }
    digitalWrite(DIG[d], COMMON_ANODE ? HIGH : LOW);                                   /* this one on */
}

void setup() {
    Serial.begin(BAUD);
    for (uint8_t i = 0; i < 8; i++) pinMode(SEG[i], OUTPUT);
    for (uint8_t i = 0; i < 4; i++) pinMode(DIG[i], OUTPUT);
    pinMode(LED_GREEN, OUTPUT); pinMode(LED_YELLOW, OUTPUT); pinMode(LED_RED, OUTPUT); pinMode(BUZZER, OUTPUT);
    /* self-test: 8.8.8.8. and all LEDs for 1 s (checks the wiring), then "bH" */
    for (uint8_t i = 0; i < 4; i++) screen[i] = 0xFF;
    digitalWrite(LED_GREEN, HIGH); digitalWrite(LED_YELLOW, HIGH); digitalWrite(LED_RED, HIGH);
    uint32_t t0 = millis();
    while (millis() - t0 < 1000) refreshDigit();
    digitalWrite(LED_GREEN, LOW); digitalWrite(LED_RED, LOW);
    screen[0] = CH_B; screen[1] = CH_H; screen[2] = CH_BLANK; screen[3] = CH_BLANK;
    t0 = millis();
    while (millis() - t0 < 1000) refreshDigit();
}

void loop() {
    uint32_t now = millis();

    /* 1. read packets */
    while (Serial.available()) {
        uint8_t r = bh_feed(&parser, (uint8_t)Serial.read());
        if (r == 1) {
            heardOk++;
            if (bh_apply(&st, parser.buf)) { lastGood = now; gapPending = 0; }
            else gapPending = 1;                    /* a packet is missing: stop trusting deltas */
        } else if (r == 2) { gapPending = 1; heardBad++; }   /* damaged packet = a lost packet */
    }
    uint8_t fresh = st.have && !gapPending && (now - lastGood < STALE_MS);
    static uint8_t wasFresh = 0;
    static uint32_t staleSince = 0;
    if (wasFresh && !fresh) staleSince = now;        /* the range always starts with "L", never a bare number */
    wasFresh = fresh;

    /* 2. ask for a keyframe when out of step (at most every 300 ms) */
    if (!fresh && now - lastAsk > 300) { Serial.write('K'); lastAsk = now; }

    /* 3. what to show */
    uint8_t alarm = 0, maybe = 0;
    if (!st.have) {                                  /* nothing known yet */
        for (uint8_t i = 0; i < 4; i++) screen[i] = CH_DASH;
    } else if (fresh) {
        showTenths(st.last[0], CH_BLANK);
        alarm = st.last[0] < ALARM_TENTHS;
#if WIRES10
        if (alarm && (now / 400) & 1) blankAll();    /* no red LED: the number flashes instead */
#endif
    } else {                                         /* always a range: never blank, never an old number as current */
        int32_t lo, hi;
        bh_range(st.last[0], now - lastGood, RATE_TENTHS_PER_S, &lo, &hi);
        maybe = lo < ALARM_TENTHS;
#if WIRES10
        /* no LEDs: "L" then the lowest it could be, "H" then the highest (every 2.4 s) */
        uint16_t ph = (now - staleSince) % 2400;
        if (ph < 400) showLetter(CH_L);
        else if (ph < 1200) showTenths(lo, CH_BLANK);
        else if (ph < 1600) showLetter(CH_H);
        else showTenths(hi, CH_BLANK);
        if (maybe && ph >= 400 && (ph < 1200 || ph >= 1600) && (now / 150) & 1) blankAll();   /* might be under 19.5: flicker */
#else
        if ((now / 700) & 1) showTenths(hi, CH_H); else showTenths(lo, CH_L);
#endif
    }
    digitalWrite(LED_GREEN, fresh ? HIGH : LOW);
    digitalWrite(LED_YELLOW, (st.have && !fresh) || (!st.have && (now / 500) & 1) ? HIGH : LOW);
    uint8_t redOn = alarm || (maybe && (now / 250) & 1);
    digitalWrite(LED_RED, redOn ? HIGH : LOW);
    digitalWrite(BUZZER, (alarm && (now % 1000) < 150) || (maybe && (now % 2000) < 80) ? HIGH : LOW);

    /* 4. send the sound level back, twice a second */
#if SEND_SOUND
    if (now - lastSound >= 500) {
        lastSound = now;
        uint8_t frame[32];
        int32_t report[3] = { analogRead(SOUND), heardOk % 100000, heardBad % 100000 };
        uint8_t n = bh_frame_vals(frame, upSeq++, report, 3);
        Serial.write(frame, n);
    }
#endif

    refreshDigit();
}
