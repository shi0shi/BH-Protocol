#!/usr/bin/env python3
"""
make_stream.py - the sender side for the BHO tiny-chip test.

Builds a moon-base life-support panel (240 x 240 screen) and 60 s of telemetry at 10 updates/s.
Writes (all little files in this folder):
  font.h        5x7 font for the chip (classic LCD character shapes)
  def.bin       the panel definition, sent ONCE (like ARINC 661's definition file), in BH nodes
  stream.bin    the update packets (BHO: 5-bit slots, prediction, Skip_N, 4-byte header + CRC-16)
  lossy.bin     the same packets over a bad link: 5% lost, 3% with a flipped bit
  truth.bin     the real values at every update (for checking the screen)

Packet = [key flag + 7-bit sequence] [body length in nodes] [body: 16-bit STACK nodes] [CRC-16]
Body, keyframe: every channel's value. Body, update: (skip, change) pairs - channels the receiver
already predicts correctly cost nothing (Skip_N).
"""
import binascii
import math
import struct

import numpy as np

FONT = {  # rows top to bottom, 5 bits each (classic HD44780-style shapes)
    " ": [0, 0, 0, 0, 0, 0, 0],
    "0": [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
    "1": [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
    "2": [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
    "3": [0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110],
    "4": [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
    "5": [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
    "6": [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
    "7": [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
    "8": [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
    "9": [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
    ".": [0, 0, 0, 0, 0, 0b01100, 0b01100],
    "-": [0, 0, 0, 0b11111, 0, 0, 0],
    ":": [0, 0b01100, 0b01100, 0, 0b01100, 0b01100, 0],
    "%": [0b11000, 0b11001, 0b00010, 0b00100, 0b01000, 0b10011, 0b00011],
    "+": [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
    "/": [0, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0],
    "A": [0b01110, 0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001],
    "B": [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
    "C": [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
    "D": [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
    "E": [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
    "F": [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
    "G": [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
    "H": [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
    "I": [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
    "J": [0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100],
    "K": [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
    "L": [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
    "M": [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
    "N": [0b10001, 0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001],
    "O": [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
    "P": [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
    "Q": [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
    "R": [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
    "S": [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
    "T": [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
    "U": [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
    "V": [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
    "W": [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010],
    "X": [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
    "Y": [0b10001, 0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100],
    "Z": [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
}
CHARS = list(FONT)
CODE = {c: i for i, c in enumerate(CHARS)}

# ---------------------------------------------------------------------------
# BH 5-bit slots (same rule as BHO aligned mode: < 31 in one slot, else 31 + 4-bit chunks)
# ---------------------------------------------------------------------------
class Slots:
    def __init__(self):
        self.s = []

    def ue(self, v):
        assert v >= 0
        if v < 31:
            self.s.append(v)
            return
        self.s.append(31)
        v -= 31
        while True:
            self.s.append((v & 15) | (16 if v >> 4 else 0))
            v >>= 4
            if not v:
                break

    def nodes(self):
        s = self.s + [0] * (-len(self.s) % 3)
        return b"".join(struct.pack(">H", (s[i] << 10) | (s[i + 1] << 5) | s[i + 2]) for i in range(0, len(s), 3))

zz = lambda v: 2 * v if v >= 0 else -2 * v - 1

# ---------------------------------------------------------------------------
# The panel (240 x 240). Kinds: 0 label, 1 number, 2 bar, 3 sweep chart, 4 clock, 5 status bar
# Colours: RGB565 picked from a small palette index
# ---------------------------------------------------------------------------
PAL = [0x0000, 0x10A6, 0xFFFF, 0x07E0, 0xF800, 0xFD20, 0x8410, 0x2D7F, 0x18E3]
#        black  navy    white   green   red     orange  grey    sky     dark
CHANNELS = [  # name, decimals, prediction (0 hold, 1 linear), low alarm, high alarm, bar min, bar max
    ("O2 %", 1, 0, 195, 235, 150, 250),
    ("CO2 PPM", 0, 0, 0, 3000, 0, 5000),
    ("PRESS KPA", 1, 0, 950, 1050, 900, 1100),
    ("TEMP C", 1, 0, 180, 270, 100, 350),
    ("BATT %", 0, 0, 20, 101, 0, 100),
    ("POWER W", 0, 0, 0, 2500, 0, 3000),
    ("CLOCK", 0, 1, -1, 10 ** 9, 0, 1),
]

def widgets():
    W = [(5, (0, 0, 240, 20)),                                        # status bar
         (0, (6, 7, 2, 1, "LIFE SUPPORT HAB-1")),                     # label x, y, colour, scale, text
         (4, (234, 6, 6))]                                            # clock: right x, y, channel
    for i, (name, dec, *_r) in enumerate(CHANNELS[:6]):
        y = 26 + i * 26
        W.append((0, (6, y + 4, 6, 1, name)))                         # small grey label
        W.append((1, (234, y, i, 2, 6)))                              # number: right x, y, channel, scale, chars
        W.append((2, (6, y + 17, 228, 5, i)))                         # bar: x, y, w, h, channel
    W.append((0, (6, 186, 6, 1, "O2 TREND")))
    W.append((3, (6, 196, 228, 40, 0)))                               # sweep chart: x, y, w, h, channel
    return W

def definition_blob():
    s = Slots()
    s.ue(len(CHANNELS))
    for name, dec, pred, lo, hi, bmin, bmax in CHANNELS:
        for v in (dec, pred, zz(lo), zz(hi), zz(bmin), zz(bmax)):
            s.ue(v)
    W = widgets()
    s.ue(len(W))
    for kind, f in W:
        s.ue(kind)
        if kind == 0:
            x, y, col, sc, text = f
            for v in (x, y, col, sc, len(text)):
                s.ue(v)
            for ch in text:
                s.ue(CODE[ch])
        else:
            for v in f:
                s.ue(v)
    return s.nodes()

# ---------------------------------------------------------------------------
# Telemetry and packets
# ---------------------------------------------------------------------------
def telemetry(n=600, seed=4):
    rng = np.random.default_rng(seed)
    rows, batt, power = [], 87.0, 1340
    for t in range(n):
        s = t / 10
        o2 = 209 + 2 * math.sin(s / 7) + rng.normal(0, 0.6)
        if 30 <= s < 42:                                   # a leak: oxygen dips below the alarm line
            o2 -= 18 * math.sin(math.pi * (s - 30) / 12)
        co2 = 800 + 6 * s + rng.normal(0, 8)
        press = 1013 + 1.5 * math.sin(s / 11) + rng.normal(0, 0.5)
        temp = 221 + 5 * math.sin(s / 19) + rng.normal(0, 0.4)
        if t % 150 == 149:
            batt -= 1
        if t % 40 == 0:
            power = int(np.clip(power + rng.integers(-60, 61), 900, 2000))
        clock = 2 * 3600 + 754 + t // 10
        rows.append([int(round(o2)), int(round(co2 / 10) * 10), int(round(press)), int(round(temp)),
                     int(batt), power + int(rng.integers(-3, 4)), clock])
    return np.array(rows)

class Sender:
    def __init__(self):
        self.seq, self.last, self.prev = 0, None, None

    def predict(self, c):
        if CHANNELS[c][2] == 1:
            return 2 * self.last[c] - self.prev[c]
        return self.last[c]

    def packet(self, vals, key):
        s = Slots()
        if key or self.last is None:
            key = True
            for v in vals:
                s.ue(zz(int(v)))
            self.prev = list(vals)
        else:
            idx = 0
            for c, v in enumerate(vals):
                r = int(v) - self.predict(c)
                if r:
                    s.ue(c - idx)
                    s.ue(zz(r))
                    idx = c + 1
            s.ue(len(vals) - idx)
            self.prev = list(self.last)
        self.last = list(vals)
        body = s.nodes()
        head = bytes([(0x80 if key else 0) | self.seq, len(body) // 2])
        self.seq = (self.seq + 1) & 127
        pkt = head + body
        return pkt + struct.pack(">H", binascii.crc_hqx(pkt, 0xFFFF)), key

def main():
    with open("font.h", "w") as f:
        f.write("/* 5x7 font, rows top to bottom, 5 bits each. Order matches the sender's character codes. */\n")
        f.write(f"#define BHO_NCHARS {len(CHARS)}\n")
        f.write("static const unsigned char BHO_FONT[BHO_NCHARS][7] = {\n")
        for ch in CHARS:
            f.write("  {" + ",".join(str(r) for r in FONT[ch]) + "},  /* '" + ch + "' */\n")
        f.write("};\n")
    d = definition_blob()
    open("def.bin", "wb").write(d)
    vals = telemetry()
    vals.astype("<i4").tofile("truth.bin")
    snd = Sender()
    pkts = [snd.packet(v, key=(t % 20 == 0)) for t, v in enumerate(vals)]
    rng = np.random.default_rng(9)
    fate = rng.random(len(vals))                                   # same bad luck for both lossy files
    snd2, ask_at = Sender(), -1                                    # with a back channel: the screen notices
    with open("lossy_ask.bin", "wb") as f:                         # a loss when the NEXT packet arrives, asks,
        for t, v in enumerate(vals):                               # and the packet after that is a keyframe
            p, key = snd2.packet(v, key=(t % 20 == 0) or t == ask_at)
            if fate[t] < 0.05:
                ask_at = max(ask_at, t + 2)
                continue
            if fate[t] < 0.08:
                b = bytearray(p)
                bit = int(np.random.default_rng(t).integers(len(b) * 8))
                b[bit // 8] ^= 1 << (bit % 8)
                p = bytes(b)
                ask_at = max(ask_at, t + 1)                        # bad CRC is seen at once
            f.write(struct.pack("<HH", t, len(p)) + p)
    rng = np.random.default_rng(9)
    with open("stream.bin", "wb") as clean, open("lossy.bin", "wb") as bad:
        for t, (p, key) in enumerate(pkts):
            clean.write(struct.pack("<HH", t, len(p)) + p)
            r = fate[t]
            if r < 0.05:
                continue                                          # lost
            if r < 0.08:
                b = bytearray(p)
                bit = int(np.random.default_rng(t).integers(len(b) * 8))
                b[bit // 8] ^= 1 << (bit % 8)                     # one flipped bit
                p = bytes(b)
            bad.write(struct.pack("<HH", t, len(p)) + p)
    sizes = [len(p) for p, _ in pkts]
    keys = [len(p) for p, k in pkts if k]
    print(f"definition (sent once): {len(d)} bytes")
    print(f"updates: {len(pkts)} packets, {sum(sizes):,} bytes total = {sum(sizes) / len(pkts):.1f} B/update "
          f"({sum(sizes) * 8 / 60 / 1000:.2f} kbit/s); keyframes {np.mean(keys):.1f} B, "
          f"other updates {np.mean([len(p) for p, k in pkts if not k]):.1f} B")

if __name__ == "__main__":
    main()
