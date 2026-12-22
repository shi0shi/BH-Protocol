// BH fan telemetry, Arduino Uno. PWM = D9 (25 kHz), Tach = D2.
// Waits for "G<seed>,<seconds>\n", then streams timestamp_ms,target_pwm_pct,actual_rpm at 10 Hz.
#include <EEPROM.h>
// EEPROM keeps one record per second (survives unplugging): count, then pwm(1) + rpm(2). Send "D" to dump.
const uint8_t TACH_PIN = 2, PWM_PIN = 9;
const unsigned long SAMPLE_MS = 100;

volatile unsigned long lastEdge = 0, periodSum = 0;
volatile unsigned int periods = 0;

void tachISR() {
  unsigned long now = micros(), dt = now - lastEdge;
  if (dt < 1500) return;                       // glitch (>20000 RPM)
  lastEdge = now;
  if (dt < 500000UL) { periodSum += dt; periods++; }
}

void setDuty(int pct) { OCR1A = (unsigned long)ICR1 * constrain(pct, 0, 100) / 100; }

bool running = false, ramping = false;
unsigned long t0, nextSample, endMs, segStart, segLen;
int duty = 0, fromDuty = 0, toDuty = 0;
unsigned int rpm = 0;

void newSegment(unsigned long t) {
  segStart = t; fromDuty = duty;
  long kind = random(3);
  ramping = (kind == 2);
  if (kind == 0)      { toDuty = random(30, 81);  segLen = random(5000, 12000); } // plateau
  else if (kind == 1) { toDuty = random(85, 101); segLen = random(800, 2500);   } // spike
  else                { toDuty = random(25, 101); segLen = random(6000, 15000); } // ramp
}

void dumpLog() {
  unsigned int count; EEPROM.get(0, count);
  if (count > 340) count = 0;
  Serial.println(F("timestamp_ms,target_pwm_pct,actual_rpm"));
  for (unsigned int i = 0; i < count; i++) {
    unsigned int r; EEPROM.get(3 + i * 3, r);
    Serial.print(i * 1000UL); Serial.print(',');
    Serial.print(EEPROM.read(2 + i * 3)); Serial.print(',');
    Serial.println(r);
  }
  Serial.println(F("END"));
}

void setup() {
  Serial.begin(115200);
  pinMode(TACH_PIN, INPUT_PULLUP);
  pinMode(PWM_PIN, OUTPUT);
  TCCR1A = _BV(COM1A1) | _BV(WGM11);             // fast PWM, TOP = ICR1
  TCCR1B = _BV(WGM13) | _BV(WGM12) | _BV(CS10);  // no prescaler
  ICR1 = 639;                                    // 16 MHz / 640 = 25 kHz
  setDuty(0);
  attachInterrupt(digitalPinToInterrupt(TACH_PIN), tachISR, FALLING);
}

void loop() {
  if (!running) {
    int c = Serial.read();
    if (c == 'D') dumpLog();
    if (c == 'G') {
      EEPROM.put(0, 0u);
      long seed = Serial.parseInt(), secs = Serial.parseInt();
      randomSeed(seed > 0 ? seed : 1);
      t0 = millis(); endMs = (secs > 0 ? secs : 120) * 1000UL;
      nextSample = 0; duty = 50; newSegment(0); running = true;
      Serial.println(F("timestamp_ms,target_pwm_pct,actual_rpm"));
    }
    return;
  }
  unsigned long t = millis() - t0;
  if (t < nextSample) return;
  if (nextSample >= endMs) { setDuty(0); running = false; Serial.println(F("END")); return; }

  // schedule uses nominal time, so the same seed always gives the same schedule
  unsigned long s = nextSample;
  if (s - segStart >= segLen) newSegment(s);
  duty = ramping ? fromDuty + (long)(toDuty - fromDuty) * (long)(s - segStart) / (long)segLen : toDuty;
  setDuty(duty);

  noInterrupts();
  unsigned long sum = periodSum, last = lastEdge; unsigned int n = periods;
  periodSum = 0; periods = 0;
  interrupts();
  if (n) rpm = 30000000UL * n / sum;             // 2 pulses per revolution
  else if (micros() - last > 500000UL) rpm = 0;  // stalled or blocked

  if (s % 1000 == 0 && s / 1000 < 340) {
    unsigned int i = s / 1000;
    EEPROM.update(2 + i * 3, duty);
    EEPROM.put(3 + i * 3, rpm);
    EEPROM.put(0, i + 1);
  }

  Serial.print(s); Serial.print(','); Serial.print(duty); Serial.print(','); Serial.println(rpm);
  nextSample += SAMPLE_MS;
}
