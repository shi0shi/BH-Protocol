#!/usr/bin/env python3
"""
bht_profile_test.py - "hot memory" server profiles for BHT.

Idea: every server's own traffic teaches a profile. When a NEW session starts,
both sides load that profile first, so the session starts warm instead of cold.

Test, for each log: learn from the first half (lines 1-1000). Then start a brand-new
session for the second half (lines 1001-2000), one message per line, and compare:
  cold          no profile (BHT as before)
  full profile  everything learned: templates, odds, word caches, recent numbers
  safe profile  templates + odds only; word caches and recent numbers wiped
                (so the profile holds no usernames, hostnames or IP addresses)

Needs bht_logs.py, bhg_v3_photo.py and the logs/ folder.
Run: python3 bht_profile_test.py
"""
import copy

import numpy as np

from bht_logs import BHT
from bhg_v3_photo import Coder

def load(name):
    return open(f"logs/{name}_2k.log", "rb").read().decode("latin-1").split("\n")

def learn(lines):
    st = BHT()
    for ln in lines:
        c = Coder()
        st.line(c, ln)
        c.finish()
    return st

def make_safe(st):
    s = copy.deepcopy(st)
    s.smru, s.words = [], {}
    for f in s.fields.values():
        f["mru"] = []
    return s

def session(lines, profile=None):
    enc = copy.deepcopy(profile) if profile else BHT()
    dec = copy.deepcopy(profile) if profile else BHT()
    total = first50 = 0
    for i, ln in enumerate(lines):
        c = Coder()
        enc.line(c, ln)
        m = c.finish()
        assert dec.line(Coder(np.unpackbits(np.frombuffer(m, np.uint8)))) == ln, "round trip failed"
        total += len(m)
        if i < 50:
            first50 += len(m)
    return total, first50

def main():
    print("Profile learned from lines 1-1000; new session on lines 1001-2000 (one message per line).\n")
    print(f"{'log':<8}| {'cold':>8}{'full profile':>14}{'safe profile':>14} | first 50 messages: "
          f"{'cold':>6}{'full':>7}{'safe':>7}")
    for name in ("Linux", "Apache", "HDFS", "OpenSSH"):
        lines = load(name)
        a, b = lines[:1000], lines[1000:]
        prof = learn(a)
        cold, full, safe = session(b), session(b, prof), session(b, make_safe(prof))
        print(f"{name:<8}| {cold[0]:>8,}{full[0]:>8,} ({full[0] / cold[0]:.2f}x){safe[0]:>8,} ({safe[0] / cold[0]:.2f}x) |"
              f"{'':>19}{cold[1]:>6,}{full[1]:>7,}{safe[1]:>7,}", flush=True)
    print("\n(x) = size compared to a cold start; below 1.00x = the profile saved bytes")

if __name__ == "__main__":
    main()
