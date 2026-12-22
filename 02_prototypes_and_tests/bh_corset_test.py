"""bh_corset_test.py - Shio's "corset" idea (Oct 21): keep the BIG values with their positions, fill the small
ones with RNG or with a gradient, and compare against the plain alternative: spend the same bits on a normal
uniform quantizer. Windows of N=64 readings.  Run: python bh_corset_test.py <SKAB/data folder>
Cost per window: k kept values (8 bits each) + their positions (log2 C(N,k)) + 16 bits (median + spread).
  RNG      : non-kept values drawn from a seeded generator inside [median-s, median+s] (receiver can repeat it)
  GRADIENT : median + (peak - median) * exp(-distance/2) from the nearest kept peak (mostly decays down)
  MEDIAN   : non-kept values = median (no randomness at all)
  QUANT    : every value quantized uniformly with the same total bits (the normal way)
Error is in standard deviations of the data (z units). RMS = typical miss; MAX = worst miss.
"""
import glob, math, os, sys
import numpy as np, pandas as pd

N = 64
rng = np.random.default_rng(7)

def cost_bits(k): return 8 * k + math.log2(math.comb(N, k)) + 16

def corset(w, k, mode):
    med = np.median(w); dev = np.abs(w - med)
    idx = np.argsort(-dev)[:k]
    out = np.full(N, med)
    rest = np.setdiff1d(np.arange(N), idx)
    s = np.std(w[rest]) if len(rest) > 1 else 0.0
    if mode == "rng":
        out[rest] = med + rng.uniform(-1.732 * s, 1.732 * s, len(rest))     # same spread as the real small values
    elif mode == "grad" and k > 0:
        d = np.min(np.abs(rest[:, None] - idx[None, :]), axis=1)
        j = idx[np.argmin(np.abs(rest[:, None] - idx[None, :]), axis=1)]
        out[rest] = med + (w[j] - med) * np.exp(-d / 2.0)
    q = 256.0; out[idx] = np.round(w[idx] * q) / q if False else w[idx]    # kept values sent (8-bit step is tiny vs window)
    return out

def quant(w, bits_total):
    b = max(1, int(bits_total // N)); lo, hi = w.min(), w.max()
    if hi == lo: return w.copy()
    L = 2 ** b - 1
    return lo + np.round((w - lo) / (hi - lo) * L) / L * (hi - lo)

def run(name, x):
    x = (x - x.mean()) / x.std()
    W = [x[i:i + N] for i in range(0, len(x) - N, N)][:600]
    print(f"\n{name}  ({len(W)} windows of {N})")
    print(f"{'k kept':>7} {'bits/win':>9} {'bits/val':>9} | {'MEDIAN rms/max':>16} {'RNG rms/max':>14} {'GRADIENT rms/max':>18} {'QUANT rms/max':>15}")
    for k in (0, 2, 4, 8, 16):
        bits = cost_bits(k); res = {}
        for m in ("median", "rng", "grad", "quant"):
            e = []
            for w in W:
                r = quant(w, bits) if m == "quant" else corset(w, k, m)
                e.append(np.abs(r - w))
            e = np.concatenate(e); res[m] = (math.sqrt((e ** 2).mean()), e.max())
        print(f"{k:>7} {bits:>9.0f} {bits/N:>9.2f} | " + " ".join(f"{res[m][0]:7.2f}/{res[m][1]:<6.2f}" for m in ("median", "rng", "grad", "quant")))

root = sys.argv[1] if len(sys.argv) > 1 else "SKAB/data"
df = pd.read_csv(os.path.join(root, "anomaly-free", "anomaly-free.csv"), sep=";", index_col="datetime")
run("SKAB Current (real, hot)", df["Current"].to_numpy(float))
run("SKAB Voltage (real, hot)", df["Voltage"].to_numpy(float))
run("Gaussian noise", rng.normal(size=40000))
run("Uniform noise", rng.uniform(size=40000))
