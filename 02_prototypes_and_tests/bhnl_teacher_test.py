#!/usr/bin/env python3
"""
bhnl_teacher_test.py - the EDUCATOR tier for BHNL: a big teacher brain teaches the tiny BHNL.

Data: SKAB (real water-pump rig, 8 sensors, 34 recordings with real faults) - same rules as before:
each recording's first 400 s = normal (learning), the rest = test, alarm line from the normal part only,
nothing ever learns from the fault labels.

  A. BHNL alone            the tiny brain learns only from its own pump's first 400 s (as before)
  B. TEACHER alone         a big brain (last 10 s -> 64 -> 16 -> 64 -> rebuilt) learns "normal" from the
                           normal part of EVERY pump (34 first-400-s parts + SKAB's fault-free recording)
  C. STUDENT, taught       the tiny BHNL first learns to COPY THE TEACHER (the teacher's rebuild is the
                           lesson), then practises 1 minute of its own pump's normal data. 5-bit, in BH nodes.
  D. STUDENT, no teacher   the tiny BHNL learns from the same pooled data itself (no teacher), then its own.
     (D shows whether the TEACHER helps, or just having seen more pumps.)

Note: B-D use the normal (first 400 s) parts of OTHER recordings too - like an educator who has seen other
pumps of the same kind. That is a different setting from the public leaderboard, which learns per recording.
Run: python3 -I bhnl_teacher_test.py realdata/SKAB/data
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bhnl_skab_test import (TRAIN, Q, K, load, windows, train_ae, quantize, ae_score, alarms, f1_far_mar,
                            nodes_for, run_brain)

TW, SW, SH, HOLD = 10, 5, 4, 3          # teacher window, student window, student squeeze, alarm hold


# ------------------------------------------------------------------ a deeper brain (the teacher)
def mlp_init(sizes, rng):
    return [(rng.normal(0, 1 / np.sqrt(a), (a, b)), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]


def mlp_fwd(P, X):
    hs = [X]
    for i, (W, b) in enumerate(P):
        z = hs[-1] @ W + b
        hs.append(np.tanh(z) if i < len(P) - 1 else z)
    return hs


def train_mlp(P, X, T, steps=3000, lr=3e-3, batch=512, seed=0):
    rng = np.random.default_rng(seed)
    m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in P]
    v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in P]
    for t in range(1, steps + 1):
        idx = rng.integers(0, len(X), batch)
        hs = mlp_fwd(P, X[idx])
        g = 2 * (hs[-1] - T[idx]) / (batch * X.shape[1])
        for i in range(len(P) - 1, -1, -1):
            W, b = P[i]
            gW, gb = hs[i].T @ g, g.sum(0)
            if i:
                g = (g @ W.T) * (1 - hs[i] ** 2)
            for j, (p, gp) in enumerate(((W, gW), (b, gb))):
                m[i][j] = 0.9 * m[i][j] + 0.1 * gp
                v[i][j] = 0.999 * v[i][j] + 0.001 * gp ** 2
                p -= lr * (m[i][j] / (1 - 0.9 ** t)) / (np.sqrt(v[i][j] / (1 - 0.999 ** t)) + 1e-8)
    return P


def mlp_score(P, Xw, W):
    r = mlp_fwd(P, Xw)[-1]
    return np.abs(r - Xw).reshape(len(Xw), W, -1).mean(1).sum(1)


# ------------------------------------------------------------------ the tiny brain, trained toward a target
def train_ae_to(X, T, H, P=None, steps=1500, lr=0.01, seed=0):
    """Same tiny BHNL as before (one squeeze layer), but it can start from P and learn to match target T."""
    rng = np.random.default_rng(seed)
    D = X.shape[1]
    if P is None:
        P = [rng.normal(0, 1 / np.sqrt(D), (D, H)), np.zeros(H), rng.normal(0, 1 / np.sqrt(H), (H, D)), np.zeros(D)]
    P = [p.copy() for p in P]
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    for t in range(1, steps + 1):
        h = np.tanh(X @ P[0] + P[1])
        r = h @ P[2] + P[3]
        g = 2 * (r - T) / T.size
        gh = g @ P[2].T * (1 - h ** 2)
        G = [X.T @ gh, gh.sum(0), h.T @ g, g.sum(0)]
        for i in range(4):
            m[i] = 0.9 * m[i] + 0.1 * G[i]
            v[i] = 0.999 * v[i] + 0.001 * G[i] ** 2
            P[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return P


def load_free(root):
    f = os.path.join(root, "anomaly-free", "anomaly-free.csv")
    df = pd.read_csv(f, sep=";", index_col="datetime")
    return df.drop(columns=[c for c in ("anomaly", "changepoint") if c in df.columns]).to_numpy(float)


def main():
    t0 = time.time()
    root = sys.argv[1] if len(sys.argv) > 1 else "realdata/SKAB/data"
    data = load(root)
    free = load_free(root)
    norm = []                                            # each pump measured against its own normal part
    for _, X, y in data:
        mu, sd = X[:TRAIN].mean(0), X[:TRAIN].std(0) + 1e-9
        norm.append(((X - mu) / sd, y))
    fmu, fsd = free.mean(0), free.std(0) + 1e-9
    freez = (free - fmu) / fsd
    pool_t = np.concatenate([windows(Z[:TRAIN], TW) for Z, _ in norm] + [windows(freez, TW)])
    pool_s = np.concatenate([windows(Z[:TRAIN], SW) for Z, _ in norm] + [windows(freez, SW)])
    print(f"pooled normal data: {len(pool_t):,} windows from {len(norm)} pumps + the fault-free recording", flush=True)

    # B. the teacher
    rng = np.random.default_rng(0)
    teacher = train_mlp(mlp_init([TW * 8, 64, 16, 64, TW * 8], rng), pool_t, pool_t, steps=4000)
    tsize = sum(W.size + b.size for W, b in teacher)
    ys, ps = [], []
    for Z, y in norm:
        tr = windows(Z[:TRAIN], TW)
        ucl = np.quantile(mlp_score(teacher, tr, TW), Q) * K
        ps.append(alarms(mlp_score(teacher, windows(Z[TRAIN - TW + 1:], TW), TW), ucl, HOLD))
        ys.append(y[TRAIN:])
    res_teacher = f1_far_mar(ys, ps)
    print("teacher", res_teacher, f"{time.time() - t0:.0f}s", flush=True)

    # the lesson: the teacher's rebuild of the student's last 5 s (the newest 5 s of its 10 s window)
    def lesson(Xs_last_t):
        r = mlp_fwd(teacher, Xs_last_t)[-1]
        return r.reshape(len(r), TW, 8)[:, TW - SW:, :].reshape(len(r), SW * 8)

    lesson_in = pool_t.reshape(len(pool_t), TW, 8)[:, TW - SW:, :].reshape(len(pool_t), SW * 8)
    lesson_out = lesson(pool_t)
    taught = train_ae_to(lesson_in, lesson_out, SH, steps=3000)              # C. copy the teacher
    selftaught = train_ae_to(pool_s, pool_s, SH, steps=3000)                 # D. no teacher, same data

    def run_student(P0):
        ys, ps, nw = [], [], 0
        for Z, y in norm:
            tr = windows(Z[:TRAIN], SW)
            P = train_ae_to(tr, tr, SH, P=P0, steps=300, lr=0.003)           # practise on its own pump
            P, codes = quantize(P)
            nw = sum(len(c) for c in codes)
            ucl = np.quantile(ae_score(P, tr, SW), Q) * K
            ps.append(alarms(ae_score(P, windows(Z[TRAIN - SW + 1:], SW), SW), ucl, HOLD))
            ys.append(y[TRAIN:])
        return f1_far_mar(ys, ps), nw

    res_alone, nw = run_brain(data, SW, SH, HOLD, quant=True)
    res_taught, _ = run_student(taught)
    res_self, _ = run_student(selftaught)
    nbytes = nodes_for(nw) * 2
    out = ["BHNL + EDUCATOR on SKAB (real pump, 34 recordings, same scoring as the public leaderboard)", "",
           f"{'brain':<52}{'F1':>6}{'false alarm %':>15}{'missed %':>10}{'size':>14}",
           f"{'leaderboard best: Conv-AE (learns per recording)':<52}{0.78:>6.2f}{13.55:>15.2f}{28.02:>10.2f}{'43.3 KB':>14}",
           f"{'A. BHNL alone (only its own pump)':<52}{res_alone[0]:>6.2f}{res_alone[1]:>15.2f}{res_alone[2]:>10.2f}"
           f"{f'{nbytes} bytes':>14}",
           f"{'B. TEACHER (big, saw every pump`s normal data)':<52}{res_teacher[0]:>6.2f}{res_teacher[1]:>15.2f}"
           f"{res_teacher[2]:>10.2f}{f'{tsize * 4 / 1024:.1f} KB':>14}",
           f"{'C. BHNL taught by the teacher, then own pump':<52}{res_taught[0]:>6.2f}{res_taught[1]:>15.2f}"
           f"{res_taught[2]:>10.2f}{f'{nbytes} bytes':>14}",
           f"{'D. BHNL on the same data, NO teacher':<52}{res_self[0]:>6.2f}{res_self[1]:>15.2f}{res_self[2]:>10.2f}"
           f"{f'{nbytes} bytes':>14}",
           "", f"Teacher: last {TW} s of 8 sensors -> 64 -> 16 -> 64 -> rebuilt, {tsize:,} weights (32-bit).",
           f"Student: last {SW} s -> {SH} -> rebuilt, 5-bit weights in BH nodes ({nbytes} bytes), alarm after {HOLD} s.",
           "B-D also learned from the normal (first 400 s) parts of the other recordings: a different setting",
           "from the leaderboard, like an educator who has seen other pumps of the same kind.",
           f"({time.time() - t0:.0f} s on a CPU)"]
    open("bhnl_teacher_results.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
