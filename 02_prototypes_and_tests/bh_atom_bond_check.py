"""bh_atom_bond_check.py - can bonding (piggyback) two sensor streams save bytes? (Oct 20, 2026)

Quick check for the BH Atom rulebook, rules C1 (temperature) and D1 (same-temperature bonding).
Data: SKAB real water-pump rig (github.com/waico/SKAB), 8 sensors, 1 reading per second.

For each sensor:
  - promise rule: value rounded to a step so it is never off by more than X (X = 0.5% of its range)
  - guess = last value; the "miss" = new value - guess (in steps)
  - TEMPERATURE = bits needed per reading for the misses (entropy). 0 = frozen, high = hot.
For each pair (A, B):
  - apart  = bits(A) + bits(B)
  - bonded = bits(A) + bits(B's miss, given A's miss)   (send A, then "how B differs")
               two ways tried: a lookup table, or B ~ k x A's miss; the cheaper is kept
  - saving = apart - bonded  (in information theory this is the MUTUAL INFORMATION of A and B)
Honest measurement: the tables are learned on the first half of the data and the bits are
counted on the second half (so the saving can't come from memorizing the answers).
Run:  python bh_atom_bond_check.py <path to SKAB/data>
"""
import glob
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

CLIP = 64  # misses bigger than +-8 steps go in one "big" bucket (+ their raw value, counted below)


def load(root):
    files = sorted(glob.glob(os.path.join(root, "valve1", "*.csv")) + glob.glob(os.path.join(root, "valve2", "*.csv")))
    dfs = [pd.read_csv(f, sep=";", index_col="datetime").drop(columns=["anomaly", "changepoint"]) for f in files]
    return dfs


def misses(df, steps):
    q = np.round(df.to_numpy(float) / steps).astype(int)
    return np.diff(q, axis=0)


def sym(m):
    return int(max(-CLIP - 1, min(CLIP + 1, m)))


def raw_bits(m):  # cost of a big miss beyond the bucket: a simple size + value code
    return 0 if abs(m) <= CLIP else 2 * math.log2(abs(m) + 1) + 2


def bits_alone(train, test):
    c = Counter(sym(v) for v in train); n = sum(c.values()); k = 2 * CLIP + 3
    return sum(-math.log2((c[sym(v)] + 0.5) / (n + 0.5 * k)) + raw_bits(v) for v in test)


def bits_given(train_a, train_b, test_a, test_b):
    tab = defaultdict(Counter)
    for a, b in zip(train_a, train_b):
        tab[sym(a)][sym(b)] += 1
    k = 2 * CLIP + 3; tot = 0.0
    for a, b in zip(test_a, test_b):
        c = tab[sym(a)]; n = sum(c.values())
        tot += -math.log2((c[sym(b)] + 0.5) / (n + 0.5 * k)) + raw_bits(b)
    return tot


def main(root):
    dfs = load(root)
    names = list(dfs[0].columns)
    allv = pd.concat(dfs).to_numpy(float)
    steps = 2 * 0.005 * (np.percentile(allv, 99.5, axis=0) - np.percentile(allv, 0.5, axis=0))
    M = np.vstack([misses(d, steps) for d in dfs])
    half = len(M) // 2
    tr, te = M[:half], M[half:]
    n_te = len(te)

    temp = [bits_alone(tr[:, i], te[:, i]) / n_te for i in range(len(names))]
    out = []
    out.append(f"SKAB valve1+valve2, {len(M)} readings per sensor (learn on first {half}, count on last {n_te})")
    out.append("Promise: every value within 0.5% of its range. Guess = last value.\n")
    out.append("TEMPERATURE of each sensor (bits per reading for the misses; 0 = frozen):")
    for i in np.argsort(temp):
        out.append(f"  {names[i]:<24} {temp[i]:5.2f} bits")

    rows = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            apart = temp[i] + temp[j]
            tab = bits_given(tr[:, i], tr[:, j], te[:, i], te[:, j]) / n_te
            x, y = tr[:, i], tr[:, j]; k = (x * y).sum() / max((x * x).sum(), 1e-9)   # B ~ k x A
            lin = bits_alone(y - np.round(k * x), te[:, j] - np.round(k * te[:, i])) / n_te
            bonded = temp[i] + min(tab, lin, temp[j])   # never forced to bond: worst case = apart
            rows.append((100 * (apart - bonded) / apart, names[i], names[j], temp[i], temp[j], apart, bonded))
    rows.sort(reverse=True)
    out.append("\nBONDING: send A, then B as 'how B differs' (best 8 and worst 4 of all 56 pairs)")
    out.append(f"  {'A (sent first)':<24} {'B (piggybacks)':<24} {'tempA':>6} {'tempB':>6} {'apart':>6} {'bonded':>7} {'saving':>7}")
    for r in rows[:8] + [None] + rows[-4:]:
        if r is None:
            out.append("  ..."); continue
        s, a, b, ta, tb, ap, bo = r
        out.append(f"  {a:<24} {b:<24} {ta:6.2f} {tb:6.2f} {ap:6.2f} {bo:7.2f} {s:6.1f}%")
    sav = np.array([r[0] for r in rows])
    out.append(f"\nPairs saving >= 25%: {int((sav >= 25).sum())} of 56.  >= 10%: {int((sav >= 10).sum())}.  Worse than apart: {int((sav < 0).sum())}.")
    gap = np.array([abs(r[3] - r[4]) for r in rows])
    close = sav[gap <= 1.0]; far = sav[gap > 1.0]
    out.append(f"Same-temperature check: pairs within 1 bit of each other save {close.mean():.1f}% on average ({len(close)} pairs);"
               f" pairs more than 1 bit apart save {far.mean():.1f}% ({len(far)} pairs).")
    txt = "\n".join(out)
    print(txt)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bh_atom_bond_results.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "SKAB/data")
