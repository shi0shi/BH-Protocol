#!/usr/bin/env python3
"""
bhnl_skab_test.py - BHNL (the tiny BH brain) on REAL sensor data.

Data: SKAB, the Skoltech Anomaly Benchmark (github.com/waico/SKAB). A real water-pump test rig with
8 sensors read once a second: 2 vibration sensors, motor current, pipe pressure, motor temperature,
water temperature, motor voltage, flow rate. 34 recordings, each with one real fault the team caused
on purpose (valves closed, pump problems, etc.), marked second by second.

The benchmark's own rules (same as its public leaderboard):
  - each recording: the first 400 seconds are for learning "normal", the rest is the test
  - nothing learns from the fault labels; the alarm line comes from the normal part only
  - scored point by point: F1 (higher is better), false alarm rate and missed alarm rate (lower is better)

BHNL: a tiny "squeeze and rebuild" brain (autoencoder). It looks at the last W seconds of all 8 sensors,
squeezes them through H numbers, and tries to rebuild them. Normal data rebuilds well; a fault doesn't.
Every weight is squeezed to 5 bits (-15..15) and packed 3 per STACK node, like the BH slots.
Alarm line: 4/3 x the 99.9% level of the rebuild error on the normal part (the leaderboard Conv-AE's rule).
An alarm needs HOLD seconds in a row over the line.

Also tested the same way: a hand rule (alarm when any sensor is far from its normal average).
Run: python3 -I bhnl_skab_test.py <path to SKAB/data>
"""
import os
import sys

import numpy as np
import pandas as pd

TRAIN = 400
Q, K = 0.999, 4 / 3
MAIN = dict(W=5, H=4, HOLD=3)            # chosen before looking at the test results

def load(root):
    files = []
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(".csv") and "anomaly-free" not in d:
                files.append(os.path.join(d, f))
    out = []
    for f in sorted(files):
        df = pd.read_csv(f, sep=";", index_col="datetime")
        X = df.drop(columns=["anomaly", "changepoint"]).to_numpy(float)
        y = df["anomaly"].to_numpy(int)
        out.append((os.path.relpath(f, root), X, y))
    return out

def windows(Z, W):
    return np.stack([Z[i - W + 1:i + 1].ravel() for i in range(W - 1, len(Z))])

def train_ae(Xw, H, seed=0, steps=1500, lr=0.01):
    rng = np.random.default_rng(seed)
    D = Xw.shape[1]
    P = [rng.normal(0, 1 / np.sqrt(D), (D, H)), np.zeros(H), rng.normal(0, 1 / np.sqrt(H), (H, D)), np.zeros(D)]
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    for t in range(1, steps + 1):
        a = Xw @ P[0] + P[1]
        h = np.tanh(a)
        r = h @ P[2] + P[3]
        g = 2 * (r - Xw) / Xw.size
        gW2, gb2 = h.T @ g, g.sum(0)
        gh = g @ P[2].T * (1 - h ** 2)
        G = [Xw.T @ gh, gh.sum(0), gW2, gb2]
        for i in range(4):
            m[i] = 0.9 * m[i] + 0.1 * G[i]
            v[i] = 0.999 * v[i] + 0.001 * G[i] ** 2
            P[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return P

def quantize(P):
    out, codes = [], []
    for p in P:
        s = np.abs(p).max() / 15 if np.abs(p).max() > 0 else 1.0
        q = np.clip(np.rint(p / s), -15, 15)
        out.append(q * s)
        codes.append(q.astype(int).ravel())
    return out, codes

def ae_score(P, Xw, W):
    r = np.tanh(Xw @ P[0] + P[1]) @ P[2] + P[3]
    err = np.abs(r - Xw).reshape(len(Xw), W, -1)
    return err.mean(1).sum(1)                        # Conv-AE style: average over time, sum over sensors

def alarms(score, ucl, hold):
    over = score > ucl
    out = np.zeros(len(score), int)
    run = 0
    for i, o in enumerate(over):
        run = run + 1 if o else 0
        if run >= hold:
            out[i - hold + 1:i + 1] = 1              # the whole run counts once confirmed
    return out

def f1_far_mar(ys, ps):
    y, p = np.concatenate(ys), np.concatenate(ps)
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn)
    return round(f1, 2), round(100 * fp / (fp + tn), 2), round(100 * fn / (fn + tp), 2)

def run_brain(data, W, H, HOLD, quant=True):
    ys, ps, nweights = [], [], 0
    for _, X, y in data:
        mu, sd = X[:TRAIN].mean(0), X[:TRAIN].std(0) + 1e-9
        Z = (X - mu) / sd
        Xtr = windows(Z[:TRAIN], W)
        P = train_ae(Xtr, H)
        if quant:
            P, codes = quantize(P)
            nweights = sum(len(c) for c in codes)
        ucl = np.quantile(ae_score(P, Xtr, W), Q) * K
        Xte = windows(Z[TRAIN - W + 1:], W)          # the test starts at second 400; earlier seconds fill the window
        ps.append(alarms(ae_score(P, Xte, W), ucl, HOLD))
        ys.append(y[TRAIN:])
    return f1_far_mar(ys, ps), nweights

def run_hand_rule(data, HOLD):
    ys, ps = [], []
    for _, X, y in data:
        mu, sd = X[:TRAIN].mean(0), X[:TRAIN].std(0) + 1e-9
        s = np.abs((X - mu) / sd).max(1)
        ucl = np.quantile(s[:TRAIN], Q) * K
        ps.append(alarms(s[TRAIN:], ucl, HOLD))
        ys.append(y[TRAIN:])
    return f1_far_mar(ys, ps)

def nodes_for(nweights, nlayers=4, sensors=8):
    weight_nodes = -(-nweights // 3)                 # three 5-bit weights per STACK node
    scale_nodes = nlayers                            # one scale per layer
    setup_nodes = 2 * sensors + 1                    # normal average + spread per sensor, alarm line (16-bit each)
    return weight_nodes + scale_nodes + setup_nodes

def main():
    data = load(sys.argv[1] if len(sys.argv) > 1 else "SKAB/data")
    print(f"SKAB: {len(data)} real recordings, {sum(len(X) for _, X, _ in data):,} seconds, 8 sensors\n")

    conv_ae_params = (8 * 32 * 7 + 32) + (32 * 16 * 7 + 16) + (16 * 16 * 7 + 16) + (16 * 32 * 7 + 32) + (32 * 7 + 1)
    print("Public leaderboard (from the SKAB README; same rules. This script's scorer gives the same numbers")
    print("when run on the leaderboard's own saved predictions, e.g. Conv-AE 0.78 / 13.55 / 28.02):")
    board = [("Conv-AE", 0.78, 13.55, 28.02), ("MSET", 0.78, 39.73, 14.13), ("T-squared+Q (PCA)", 0.76, 26.62, 24.92),
             ("LSTM-AE", 0.74, 29.96, 25.92), ("T-squared", 0.66, 19.21, 42.6), ("Isolation forest", 0.29, 2.56, 82.89)]
    print(f"  {'method':<40}{'F1':>6}{'false alarm %':>15}{'missed %':>10}{'size':>22}")
    for n, f, a, m in board:
        size = f"{conv_ae_params:,} numbers = {conv_ae_params * 4 / 1024:.1f} KB" if n == "Conv-AE" else ""
        print(f"  {n:<40}{f:>6.2f}{a:>15.2f}{m:>10.2f}  {size}")

    print("\nRun here, same rules:")
    (f, a, m) = run_hand_rule(data, MAIN["HOLD"])
    print(f"  {'hand rule (any sensor far from normal)':<40}{f:>6.2f}{a:>15.2f}{m:>10.2f}  {'17 numbers'}")
    (f, a, m), _ = run_brain(data, **MAIN, quant=False)
    print(f"  {'BHNL, full-precision weights':<40}{f:>6.2f}{a:>15.2f}{m:>10.2f}")
    (f, a, m), nw = run_brain(data, **MAIN, quant=True)
    nn = nodes_for(nw)
    print(f"  {'BHNL, 5-bit weights in BH nodes':<40}{f:>6.2f}{a:>15.2f}{m:>10.2f}  {nn} nodes = {nn * 2} bytes")
    print(f"\n  main BHNL: last {MAIN['W']} s of 8 sensors -> {MAIN['H']} numbers -> rebuilt; {nw} weights; "
          f"alarm after {MAIN['HOLD']} s in a row over the line")
    print(f"  Conv-AE is {conv_ae_params * 4 / (nn * 2):,.0f}x bigger (as 32-bit numbers) than BHNL in BH nodes")

    print("\nOther brain sizes (to show the result is not one lucky setting):")
    print(f"  {'window s':>9}{'squeeze to':>11}{'hold s':>8}{'F1':>6}{'false alarm %':>15}{'missed %':>10}{'bytes':>8}")
    for W in (1, 5, 10):
        for H in (2, 4):
            for HOLD in (1, 3):
                (f, a, m), nw = run_brain(data, W, H, HOLD)
                print(f"  {W:>9}{H:>11}{HOLD:>8}{f:>6.2f}{a:>15.2f}{m:>10.2f}{nodes_for(nw) * 2:>8}", flush=True)

if __name__ == "__main__":
    main()
