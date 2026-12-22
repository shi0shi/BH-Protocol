#!/usr/bin/env python3
"""
bh_brain_test.py - BHN, a tiny brain that lives in BH nodes.

Job: on the screen's own chip, spot an oxygen leak EARLY, before the reading crosses the 19.5% alarm
line, without crying wolf at normal wobbles.

The brain: 16 inputs (the last 16 seconds of oxygen, relative to 16 s ago) -> 8 hidden -> 1 output.
145 numbers. Each is squeezed to 5 bits (-15..+15 times a scale), three per STACK node:
49 nodes = 98 bytes, plus one scale node per layer.

Compared on 400 new 10-minute test runs (half with a leak), against:
  threshold   the normal alarm: oxygen below 19.5%
  slope rule  a hand-made rule: "average dropped more than D in the last 12 s" (D tuned like the brain)
Data is simulated (no real habitat logs): noise, slow drift, crew-activity dips, door-open blips,
sensor glitches, and leaks of different speeds.
Run: python3 bh_brain_test.py
"""
import numpy as np

W_IN, HID, ALARM = 16, 8, 195          # window (s), hidden units, alarm line (tenths of a percent)

def run(rng, leak, minutes=10):
    n = minutes * 60
    t = np.arange(n)
    o2 = 209 + 2 * np.sin(t / 90 + rng.uniform(0, 6)) + rng.normal(0, 0.6, n)
    for _ in range(rng.integers(0, 4)):                          # crew-activity dips (normal)
        s, w, a = rng.integers(0, n), rng.integers(30, 120), rng.uniform(1, 3)
        o2 -= a * np.exp(-0.5 * ((t - s) / (w / 3)) ** 2)
    for _ in range(rng.integers(0, 3)):                          # door opens: quick small blip
        s = rng.integers(0, n - 15)
        o2[s:s + 10] -= rng.uniform(1, 2.5) * np.exp(-np.arange(10) / 4)
    for _ in range(rng.integers(0, 4)):                          # sensor glitch: one bad sample
        o2[rng.integers(0, n)] -= rng.uniform(2, 5)
    start = None
    if leak:
        start = int(rng.integers(120, n - 200))
        rate = rng.uniform(0.08, 0.5)                            # tenths of a percent per second
        o2[start:] -= rate * np.arange(n - start)
    return np.round(o2), start

def windows(o2):
    X = np.stack([o2[i - W_IN:i] - o2[i - W_IN] for i in range(W_IN, len(o2) + 1)])
    return X / 5.0

def make_set(rng, runs):
    Xs, ys = [], []
    for k in range(runs):
        o2, start = run(rng, leak=k % 2 == 0)
        X = windows(o2)
        y = np.zeros(len(X))
        if start is not None:
            idx = np.arange(W_IN - 1, len(o2))                   # time index of each window's end
            drop = np.maximum(0, (o2[start] - o2[idx]))
            y[(idx > start + 3) & (drop >= 1.0)] = 1
        Xs.append(X); ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)

def train(X, y, seed=0, epochs=60, lr=0.05):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.3, (W_IN, HID)); b1 = np.zeros(HID)
    W2 = rng.normal(0, 0.3, HID); b2 = 0.0
    pos = y.mean()
    wt = np.where(y > 0, 0.5 / pos, 0.5 / (1 - pos))
    for ep in range(epochs):
        order = rng.permutation(len(X))
        for k in range(0, len(X), 512):
            i = order[k:k + 512]
            h = np.maximum(0, X[i] @ W1 + b1)
            p = 1 / (1 + np.exp(-(h @ W2 + b2)))
            g = (p - y[i]) * wt[i] / len(i)
            gW2, gb2 = h.T @ g, g.sum()
            gh = np.outer(g, W2) * (h > 0)
            W1 -= lr * X[i].T @ gh; b1 -= lr * gh.sum(0)
            W2 -= lr * gW2; b2 -= lr * gb2
    return [W1, b1, W2, np.array([b2])]

def quantize(params):
    """Each layer's numbers -> 5-bit whole numbers (-15..15) times one scale per layer."""
    out, codes = [], []
    for P in params:
        s = np.abs(P).max() / 15 if np.abs(P).max() > 0 else 1.0
        q = np.clip(np.rint(P / s), -15, 15)
        out.append(q * s)
        codes.append(q.astype(int).ravel())
    return out, codes

def score(params, X):
    W1, b1, W2, b2 = params
    return 1 / (1 + np.exp(-(np.maximum(0, X @ W1 + b1) @ W2 + b2[0])))

def evaluate(detector, rng, runs=400):
    """Seconds of warning before the 19.5% alarm, missed leaks, false alarms per hour."""
    leads, missed, false_alarms, quiet_hours = [], 0, 0, 0.0
    for k in range(runs):
        o2, start = run(rng, leak=k % 2 == 0)
        fire = detector(o2)                                     # time index of first alarm, or None
        cross = np.argmax(o2 < ALARM) if (o2 < ALARM).any() else None
        if start is None:
            quiet_hours += len(o2) / 3600
            if fire is not None:
                false_alarms += 1
        else:
            if fire is None or fire < start:
                missed += fire is None
                false_alarms += fire is not None and fire < start
            elif cross is not None:
                leads.append(cross - fire)
    return np.median(leads), np.mean(leads), missed, false_alarms / quiet_hours

def first_fire(signal, hold=3):
    run_len = 0
    for i, s in enumerate(signal):
        run_len = run_len + 1 if s else 0
        if run_len >= hold:
            return i
    return None

def main():
    rng = np.random.default_rng(1)
    X, y = make_set(rng, 300)
    params = train(X, y, epochs=120)
    qparams, codes = quantize(params)
    n_numbers = sum(len(c) for c in codes)
    nodes = -(-n_numbers // 3) + len(codes)                      # 3 per node + one scale node per layer
    print(f"BHN brain: {n_numbers} numbers at 5 bits -> {nodes} BH nodes = {nodes * 2} bytes\n")

    def brain(o2, thr, hold):
        sc = score(qparams, windows(o2))
        return first_fire(np.r_[np.zeros(W_IN - 1, bool), sc > thr], hold)

    def slope(o2, D, hold):
        d = np.array([o2[i - 4:i].mean() - o2[i - 16:i - 12].mean() for i in range(16, len(o2) + 1)])
        return first_fire(np.r_[np.zeros(15, bool), d < -D], hold)

    def threshold(o2):
        return first_fire(o2 < ALARM, hold=1)

    # settings picked on separate tuning runs: most warning with no missed leaks and <= 0.5 false alarms/hour
    def pick(cands):
        scored = [(c, evaluate(f, np.random.default_rng(2), 100)) for c, f in cands]
        return min(scored, key=lambda t: (t[1][3] > 0.5, t[1][2], -t[1][0]))[0]
    tb = pick([((thr, h), lambda o, a=thr, b=h: brain(o, a, b)) for thr in (0.9, 0.97, 0.99, 0.997) for h in (3, 5, 8)])
    ts = pick([((D, h), lambda o, a=D, b=h: slope(o, a, b)) for D in (1.0, 1.5, 2.0, 2.5, 3.0) for h in (3, 5, 8)])
    print(f"{'detector':<36}{'warning before alarm':>22}{'missed leaks':>14}{'false alarms/hour':>19}")
    for label, det in (("threshold (oxygen < 19.5%)", threshold),
                       (f"slope rule (drop > {ts[0] / 10:.2f}% in 12 s)", lambda o: slope(o, *ts)),
                       (f"BHN brain, {nodes * 2} bytes", lambda o: brain(o, *tb))):
        med, mean, miss, fa = evaluate(det, np.random.default_rng(3))
        print(f"{label:<36}{f'{med:.0f} s (avg {mean:.0f} s)':>22}{miss:>14}{fa:>19.2f}")
    print("\n(400 new test runs, 10 minutes each, half with a leak; 'warning' = seconds earlier than the 19.5% alarm)")
    np.array([c for cs in codes for c in cs], np.int8).tofile("bhn_weights.bin")

if __name__ == "__main__":
    main()
