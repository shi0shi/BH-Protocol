#!/usr/bin/env python3
"""
make_attack.py - the attacker. Same panel and telemetry as make_stream.py.

During the oxygen leak (t = 30 s to 42 s) an attacker tries to make the screen say "all fine":
  replay    plays back keyframes recorded at t = 10 s (oxygen normal), every other step
  forge     sends a fake keyframe each step: real values, but oxygen set to a normal 21.0 %
            (with the old CRC version this is easy: anyone can compute a CRC)
  swap      every 10th step, blocks the real packet and sends a fake one in its place
  guess     (sealed version only) 200 fake packets per step with random seals: 24,000 tries

Writes, for the PC test bench (each entry = time step, length, packet):
  secure.bin          sealed packets, clean link          (BHK: 4-byte seal instead of CRC-16)
  secure_lossy.bin    sealed packets, same bad link as lossy.bin
  attack_crc.bin      old CRC-only packets + attacks
  attack_bhk.bin      sealed packets + attacks
"""
import binascii
import struct
import sys

import numpy as np

import bhk_py
from make_stream import Sender, Slots, telemetry, zz

KEY = bytes(0xA0 + i for i in range(32))   # 256-bit master key, loaded at pairing (test key only)
KMAC, KENC = bhk_py.derive(KEY)
PANEL = 1
LEAK = range(300, 420)
TAG = int(sys.argv[1]) if len(sys.argv) > 1 else 4      # seal length: 4 or 8 bytes

def seal(counter, pkt):
    return bhk_py.tag(KMAC, PANEL, counter, pkt, TAG)

def hide(counter, body):
    return bhk_py.chacha20(KENC, bhk_py.nonce(PANEL, counter), 0, body)

class SecureSender(Sender):
    """Same packets as BHO, but: the hidden counter keeps counting past 127, keyframes carry its high
    part, and a 4-byte seal replaces the CRC-16."""
    def __init__(self, start=5000):
        super().__init__()
        self.ctr = start
        self.plain_bodies, self.sent_bodies = [], []

    def packet(self, vals, key):
        s, clear = Slots(), b""
        if key or self.last is None:
            key = True
            c = Slots()
            c.ue(self.ctr >> 7)                       # counter's high part stays readable
            clear = c.nodes()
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
        body = clear + hide(self.ctr, s.nodes())       # values hidden with ChaCha20
        head = bytes([(0x80 if key else 0) | (self.ctr & 127), len(body) // 2])
        pkt = head + body
        out = pkt + seal(self.ctr, pkt)                # seal over what is actually sent
        self.ctr += 1
        self.plain_bodies.append((key, s.nodes()))
        self.sent_bodies.append(body)
        return out, key

def keyframe_crc(vals, seq):
    s = Slots()
    for v in vals:
        s.ue(zz(int(v)))
    body = s.nodes()
    pkt = bytes([0x80 | (seq & 127), len(body) // 2]) + body
    return pkt + struct.pack(">H", binascii.crc_hqx(pkt, 0xFFFF))

def keyframe_fake_seal(vals, ctr, rng):
    c, s = Slots(), Slots()
    c.ue(ctr >> 7)
    for v in vals:
        s.ue(zz(int(v)))
    body = c.nodes() + s.nodes()                    # attacker has no key: can't hide or seal properly
    pkt = bytes([0x80 | (ctr & 127), len(body) // 2]) + body
    return pkt + rng.integers(0, 256, TAG, dtype=np.uint8).tobytes()

def entry(t, p):
    return struct.pack("<HH", t, len(p)) + p

def main():
    vals = telemetry()
    rng = np.random.default_rng(11)

    # clean + bad link, sealed
    snd = SecureSender()
    sealed = [snd.packet(v, key=(t % 20 == 0)) for t, v in enumerate(vals)]
    fate = np.random.default_rng(9).random(len(vals))
    with open(f"secure{TAG}.bin", "wb") as f, open(f"secure_lossy{TAG}.bin", "wb") as g:
        for t, (p, _) in enumerate(sealed):
            f.write(entry(t, p))
            if fate[t] < 0.05:
                continue
            if fate[t] < 0.08:
                b = bytearray(p)
                bit = int(np.random.default_rng(t).integers(len(b) * 8))
                b[bit // 8] ^= 1 << (bit % 8)
                p = bytes(b)
            g.write(entry(t, p))

    # attacks on the old CRC-only version
    crc_snd = Sender()
    crc_pk = [crc_snd.packet(v, key=(t % 20 == 0)) for t, v in enumerate(vals)]
    recorded_crc = [p for t, (p, k) in enumerate(crc_pk) if k and 100 <= t < 140]
    recorded_bhk = [p for t, (p, k) in enumerate(sealed) if k and 100 <= t < 140]
    n_attack = {"replay": 0, "forge": 0, "swap": 0, "guess": 0}
    with open("attack_crc.bin", "wb") as f:
        for t, (p, _) in enumerate(crc_pk):
            fake_vals = list(vals[t]); fake_vals[0] = 210
            if t in LEAK and t % 10 == 5:
                f.write(entry(t, keyframe_crc(fake_vals, p[0] & 127)))          # swap
                n_attack["swap"] += 1
                continue
            f.write(entry(t, p))
            if t in LEAK:
                if t % 2 == 0:
                    f.write(entry(t, recorded_crc[(t // 2) % len(recorded_crc)]))   # replay
                    n_attack["replay"] += 1
                f.write(entry(t, keyframe_crc(fake_vals, p[0] & 127)))          # forge
                n_attack["forge"] += 1
    # the same attacks on the sealed version (+ guessing)
    with open(f"attack_bhk{TAG}.bin", "wb") as f:
        for t, (p, _) in enumerate(sealed):
            ctr = 5000 + t
            fake_vals = list(vals[t]); fake_vals[0] = 210
            if t in LEAK and t % 10 == 5:
                f.write(entry(t, keyframe_fake_seal(fake_vals, ctr, rng)))      # swap
                continue
            f.write(entry(t, p))
            if t in LEAK:
                if t % 2 == 0:
                    f.write(entry(t, recorded_bhk[(t // 2) % len(recorded_bhk)]))   # replay
                f.write(entry(t, keyframe_fake_seal(fake_vals, ctr + 1, rng)))  # forge (next counter)
                for _ in range(200):                                            # guess the seal
                    f.write(entry(t, keyframe_fake_seal(fake_vals, ctr + 1, rng)))
                    n_attack["guess"] += 1
    print("attacks during the leak:", n_attack)
    print(f"seal {TAG} bytes: sealed + hidden packets {np.mean([len(p) for p, _ in sealed]):.1f} B/update on average "
          f"(CRC version {np.mean([len(p) for p, _ in crc_pk]):.1f} B)")
    # what an eavesdropper sees: same plain body, different sent bytes?
    plain, sent = snd.plain_bodies, snd.sent_bodies
    same_plain = [(i, j) for i in range(len(plain)) for j in range(i + 1, min(i + 40, len(plain)))
                  if plain[i] == plain[j] and not plain[i][0]]
    same_sent = sum(sent[i] == sent[j] for i, j in same_plain)
    print(f"eavesdropper: {len(same_plain)} pairs of updates had identical values-to-send; "
          f"{same_sent} of those looked identical on the air")

if __name__ == "__main__":
    main()
