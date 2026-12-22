#!/usr/bin/env python3
"""
bhnl_link_test.py - can BHNL make BH send data FASTER, not just spot trouble?

Idea: both ends hold the same tiny brain (the shared library). Every second, both brains guess the
next readings from what they already know. The sender only sends the SURPRISE: how far the real
reading is from the guess. Same BHO update format as the tiny-chip test: (skip, change) pairs in
5-bit slots, three per node. No change to the node.

Promise rule: every reading on the receiver is within X of the real one (X = 1/4 of the sensor's
second-to-second noise, the same promise as the telescope tests). The surprise is rounded INSIDE the
loop, so the promise is kept every second, faults included. The script checks it.

Data: SKAB real water-pump rig (8 sensors, once a second). The brain and the other guessers learn
only from the separate fault-free recording; they are tested on the 34 recordings with real faults.

Guessers compared (all send the same kind of packet):
  plain 16-bit   no guessing: 8 values x 2 bytes
  hold           BHO today: "same as last second"
  linear         BHO today: "keeps going the same way"
  VAR            a classic statistics guesser (least squares on the last 3 seconds of all sensors)
  BHNL           tiny brain: last 3 seconds of all 8 sensors -> 8 hidden -> next second's change
Run: python3 -I bhnl_link_test.py <path to SKAB/data>
"""
import os
import sys

import numpy as np
import pandas as pd

W, H = 3, 8

def read(path):
    df = pd.read_csv(path, sep=";", index_col="datetime")
    y = df["anomaly"].to_numpy(int) if "anomaly" in df else np.zeros(len(df), int)
    X = df[[c for c in df.columns if c not in ("anomaly", "changepoint")]].to_numpy(float)
    return X, y

def load(root):
    free, recs = None, []
    for d, _, fs in os.walk(root):
        for f in sorted(fs):
            if f.endswith(".csv"):
                p = os.path.join(d, f)
                if "anomaly-free" in p:
                    free = read(p)[0]
                else:
                    recs.append(read(p))
    return free, recs

def ue_len(v):
    return 1 if v < 31 else 1 + 1 + (max(v - 31, 1).bit_length() - 1) // 4

zz = lambda v: 2 * v if v >= 0 else -2 * v - 1

def update_slots(q):
    """BHO update: (skip, change) pairs for channels whose surprise isn't 0, then the final skip."""
    n, idx = 0, 0
    for c, v in enumerate(q):
        if v:
            n += ue_len(c - idx) + ue_len(zz(int(v)))
            idx = c + 1
    return n + ue_len(len(q) - idx)

def features(hist, noise):
    """Offset-free view of the last W seconds: each past value minus the newest, in noise units."""
    last = hist[-1]
    return ((hist[:-1] - last) / noise).ravel()

def train_brain(free, noise, steps=3000, lr=0.01, seed=0):
    Xs = np.stack([features(free[i - W:i], noise) for i in range(W, len(free))])
    Ys = np.stack([(free[i] - free[i - 1]) / noise for i in range(W, len(free))])
    rng = np.random.default_rng(seed)
    D = Xs.shape[1]
    P = [rng.normal(0, 1 / np.sqrt(D), (D, H)), np.zeros(H), rng.normal(0, 1 / np.sqrt(H), (H, 8)), np.zeros(8)]
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    for t in range(1, steps + 1):
        h = np.tanh(Xs @ P[0] + P[1])
        g = 2 * (h @ P[2] + P[3] - Ys) / Ys.size
        gh = g @ P[2].T * (1 - h ** 2)
        G = [Xs.T @ gh, gh.sum(0), h.T @ g, g.sum(0)]
        for i in range(4):
            m[i] = 0.9 * m[i] + 0.1 * G[i]
            v[i] = 0.999 * v[i] + 0.001 * G[i] ** 2
            P[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    Q = []
    for p in P:                                   # 5-bit weights, one scale per layer
        s = np.abs(p).max() / 15
        Q.append(np.clip(np.rint(p / s), -15, 15) * s)
    return Q, sum(p.size for p in P)

def train_var(free, noise):
    Xs = np.stack([features(free[i - W:i], noise) for i in range(W, len(free))])
    Ys = np.stack([(free[i] - free[i - 1]) / noise for i in range(W, len(free))])
    A = np.c_[Xs, np.ones(len(Xs))]
    coef, *_ = np.linalg.lstsq(A, Ys, rcond=None)
    return coef

def run(recs, guess, X):
    """Send every recording with one guesser. Returns bytes per second (normal, fault) and broken promises."""
    nb, fb, broken, total = [], [], 0, 0
    for vals, y in recs:
        recon = list(vals[:W])                    # the first seconds come in a keyframe (same for every guesser)
        for t in range(W, len(vals)):
            g = guess(np.array(recon[-W:]))
            q = np.rint((vals[t] - g) / (2 * X))  # the surprise, rounded inside the loop
            r = g + q * 2 * X
            broken += int((np.abs(r - vals[t]) > X * (1 + 1e-9)).sum())
            total += 8
            recon.append(r)
            b = 2 * -(-update_slots(q) // 3)
            (fb if y[t] else nb).append(b)
    return np.mean(nb), np.mean(fb), broken, total

def main():
    free, recs = load(sys.argv[1] if len(sys.argv) > 1 else "SKAB/data")
    noise = np.diff(free, axis=0).std(0) / np.sqrt(2) + 1e-9
    print(f"Fault-free recording for learning: {len(free):,} s. Test: {len(recs)} recordings with real faults, "
          f"{sum(len(v) for v, _ in recs):,} s, 8 sensors.")
    brain, nw = train_brain(free, noise)
    for frac in (0.25, 1, 4):
        promise(recs, noise, frac, brain, nw, free)

def promise(recs, noise, frac, brain, nw, free):
    X = noise * frac
    print(f"\n=== Promise: every reading within {frac:g} x that sensor's second-to-second noise ===")
    var = train_var(free, noise)
    brain_bytes = 2 * (-(-nw // 3) + 4 + 8)       # weights 3 per node + 4 layer scales + 8 noise levels
    guessers = [
        ("hold (BHO today)", lambda h: h[-1]),
        ("linear (BHO today)", lambda h: 2 * h[-1] - h[-2]),
        ("VAR (classic statistics)", lambda h: h[-1] + noise * (np.r_[features(h, noise), 1] @ var)),
        (f"BHNL brain ({brain_bytes} bytes, sent once)",
         lambda h: h[-1] + noise * (np.tanh(features(h, noise) @ brain[0] + brain[1]) @ brain[2] + brain[3])),
    ]
    print(f"{'guesser':<36}{'bytes/s normal':>16}{'bytes/s in faults':>19}{'fault vs normal':>17}{'promises broken':>17}")
    print(f"{'plain 16-bit, no guessing':<36}{16:>16.2f}{16:>19.2f}{1:>16.2f}x{'(rounded, 0)':>17}")
    res = {}
    for name, g in guessers:
        n, f, broken, total = run(recs, g, X)
        res[name] = n
        print(f"{name:<36}{n:>16.2f}{f:>19.2f}{f / n:>16.2f}x{f'{broken} of {total:,}':>17}", flush=True)
    hold = res["hold (BHO today)"]
    best = min(res, key=res.get)
    print(f"\nBest guesser: {best}: {100 * (1 - res[best] / hold):.0f}% fewer bytes than BHO's hold rule, "
          f"{16 / res[best]:.1f}x fewer than plain 16-bit.")
    print("(bytes = BHO update body only; the 4-byte header or seal is the same for every guesser)")

if __name__ == "__main__":
    main()
