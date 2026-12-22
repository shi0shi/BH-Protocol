#!/usr/bin/env python3
"""bht_teacher.py - the text teacher for BHT-P: a small network that guesses the next letter from the last TL letters.

It is one more input to BHT-P's mixer (bhtp.c), so it can only help: if it guesses badly, the mixer learns to ignore
it. Like the picture teacher, it runs in WHOLE NUMBERS ONLY (int8 weights, int32 sums, shifts, a fixed exp table), so
the sender and the receiver get exactly the same odds on any computer. Training happens in normal decimals (numpy here,
PyTorch on the RTX 3090: bht_teacher_train.py), then the weights are rounded to whole numbers ("quantized").

Network:  last TL letters -> each looked up in a table of TE numbers -> TH hidden units (ReLU, 0..255) -> 256 scores
File (.bhtm): npz with the whole-number weights + shifts; its ID is the SHA-256 of the file (a declared library link:
a message coded with a teacher names the teacher, and a receiver without that exact file refuses).

CPU use:  python bht_teacher.py train <text file or folder> out.bhtm [--tl 8 --te 16 --th 128 --epochs 6]
"""
import hashlib
import io
import os
import sys
import time

import numpy as np

TERM = 10
LN2 = np.log(2.0)


# ------------------------------------------------------------------------------------------- data
def read_texts(path):
    """A .txt/.tsv file or a folder of them -> list of messages (one per line). For the SMS file: ham only."""
    files = [path] if os.path.isfile(path) else [os.path.join(dp, f) for dp, _, fs in os.walk(path) for f in fs
                                                  if f.endswith((".txt", ".tsv"))]
    out = []
    for f in sorted(files):
        for ln in open(f, encoding="utf-8", errors="replace"):
            ln = ln.rstrip("\n")
            if f.endswith(".tsv") and "\t" in ln:
                tag, ln = ln.split("\t", 1)
                if tag == "spam":
                    continue
            if ln:
                out.append(ln)
    return out


def samples(msgs, TL):
    """Every position of every message: the last TL bytes before it (newline = start of message) and the byte."""
    X, Y = [], []
    for m in msgs:
        b = list(m.encode("utf-8")) + [TERM]
        hist = [TERM] * TL
        for c in b:
            X.append(hist[:]); Y.append(c)
            hist = [c] + hist[:-1]
    return np.array(X, np.int32), np.array(Y, np.int32)


# ------------------------------------------------------------------------------------------- float model (numpy)
class FloatNet:
    def __init__(self, TL=8, TE=16, TH=128, seed=0):
        r = np.random.default_rng(seed)
        self.TL, self.TE, self.TH = TL, TE, TH
        self.E = r.normal(0, 0.5, (256, TE)).astype(np.float32)
        self.W1 = (r.normal(0, 1, (TH, TL * TE)) / np.sqrt(TL * TE)).astype(np.float32)
        self.b1 = np.zeros(TH, np.float32)
        self.W2 = (r.normal(0, 1, (256, TH)) / np.sqrt(TH)).astype(np.float32)
        self.b2 = np.zeros(256, np.float32)

    def params(self):
        return [self.E, self.W1, self.b1, self.W2, self.b2]

    def forward(self, X):
        x = self.E[X].reshape(len(X), -1)
        hp = x @ self.W1.T + self.b1
        h = np.maximum(hp, 0)
        lg = h @ self.W2.T + self.b2
        return x, hp, h, lg

    def loss_grad(self, X, Y):
        x, hp, h, lg = self.forward(X)
        lg = lg - lg.max(1, keepdims=True)
        p = np.exp(lg); p /= p.sum(1, keepdims=True)
        n = len(Y)
        loss = -np.log(p[np.arange(n), Y] + 1e-12).mean() / LN2       # bits per letter
        d = p; d[np.arange(n), Y] -= 1; d /= n
        gW2 = d.T @ h; gb2 = d.sum(0)
        dh = d @ self.W2; dh[hp <= 0] = 0
        gW1 = dh.T @ x; gb1 = dh.sum(0)
        dx = (dh @ self.W1).reshape(n, self.TL, self.TE)
        gE = np.zeros_like(self.E)
        np.add.at(gE, X, dx)
        return loss, [gE, gW1, gb1, gW2, gb2]

    def bits(self, X, Y, bs=4096):
        tot = 0.0
        for s in range(0, len(Y), bs):
            lg = self.forward(X[s:s + bs])[3]
            lg = lg - lg.max(1, keepdims=True)
            lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
            tot -= lp[np.arange(len(lg)), Y[s:s + bs]].sum()
        return tot / LN2 / len(Y)


def train_numpy(msgs, TL=8, TE=16, TH=128, epochs=6, bs=256, lr=2e-3, seed=0, log=print):
    X, Y = samples(msgs, TL)
    net = FloatNet(TL, TE, TH, seed)
    ps = net.params()
    m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]
    r = np.random.default_rng(seed); t = 0
    for ep in range(epochs):
        order = r.permutation(len(Y)); tl = []
        for s in range(0, len(Y), bs):
            i = order[s:s + bs]
            loss, gs = net.loss_grad(X[i], Y[i]); tl.append(loss); t += 1
            for p, g, mm, vv in zip(ps, gs, m, v):
                mm *= 0.9; mm += 0.1 * g; vv *= 0.999; vv += 0.001 * g * g
                p -= lr * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
        log(f"  epoch {ep + 1}/{epochs}: {np.mean(tl):.3f} bits per letter (training)")
    return net


# ------------------------------------------------------------------------------------------- whole numbers
def calibrate(net, X_cal):
    """Choose the whole-number scales (shared by quantize() and the 3090 trainer's integer-rounded training)."""
    E, W1, b1, W2, b2 = [np.asarray(p, np.float64) for p in net.params()]
    sE = 127 / max(np.abs(E).max(), 1e-9)
    s1 = 127 / max(np.abs(W1).max(), 1e-9)
    x = E[X_cal].reshape(len(X_cal), -1)
    h = np.maximum(x @ W1.T + b1, 0)
    hmax = max(np.percentile(h, 99.9), 1e-6)
    sh1 = int(max(0, np.ceil(np.log2(sE * s1 * hmax / 255))))
    sH = sE * s1 / 2 ** sh1                          # hidden unit value in the whole-number version = h * sH
    unit = 8 / LN2                                   # logits in 1/8 of a bit
    sh2 = max(int(np.floor(np.log2(127 * sH / (np.abs(W2).max() * unit)))), 0)
    s2 = unit * 2 ** sh2 / sH
    return dict(sE=sE, s1=s1, sh1=sh1, s2=s2, sh2=sh2, unit=unit)


def quantize(net, X_cal=None, scales=None):
    """Float net -> whole-number teacher dict (the exact maths bhtp.c runs)."""
    sc = scales or calibrate(net, X_cal)
    E, W1, b1, W2, b2 = [np.asarray(p, np.float64) for p in net.params()]
    return dict(TL=net.TL, TE=net.TE, TH=net.TH, sh1=sc["sh1"], sh2=sc["sh2"],
                emb=np.clip(np.round(E * sc["sE"]), -127, 127).astype(np.int8),
                w1=np.clip(np.round(W1 * sc["s1"]), -127, 127).astype(np.int8),
                b1=np.round(b1 * sc["sE"] * sc["s1"]).astype(np.int32),
                w2=np.clip(np.round(W2 * sc["s2"]), -127, 127).astype(np.int8),
                b2=np.round(b2 * sc["unit"] * 2 ** sc["sh2"]).astype(np.int32))


EXP2 = np.array([256, 279, 304, 332, 362, 395, 431, 470, 512, 558, 609, 664, 724, 790, 861, 939, 1024, 1117, 1218, 1328,
                 1448, 1579, 1722, 1878, 2048, 2233, 2435, 2656, 2896, 3158, 3444, 3756, 4096, 4467, 4871, 5312, 5793,
                 6317, 6889, 7512, 8192, 8933, 9742, 10624, 11585, 12634, 13777, 15024, 16384, 17867, 19484, 21247,
                 23170, 25268, 27554, 30048, 32768, 35734, 38968, 42495, 46341, 50535, 55109, 60097], np.int64)


def int_odds(q, X):
    """Whole-number forward pass (same as bhtp.c teacher_run): odds (counts) of each next byte. X: (n, TL)."""
    x = q["emb"].astype(np.int64)[X].reshape(len(X), -1)
    hs = x @ q["w1"].astype(np.int64).T + q["b1"]
    h = np.clip(hs >> q["sh1"], 0, 255)
    lg = (h @ q["w2"].astype(np.int64).T + q["b2"]) >> q["sh2"]
    d = lg.max(1, keepdims=True) - lg
    v = np.where(d >= 128, 1, ((EXP2[63 - (np.minimum(d, 127) & 63)] >> (8 * (np.minimum(d, 127) >> 6))) >> 6) + 1)
    return v


def int_bits(q, X, Y, bs=4096):
    tot = 0.0
    for s in range(0, len(Y), bs):
        v = int_odds(q, X[s:s + bs]).astype(np.float64)
        tot -= np.log2(v[np.arange(len(v)), Y[s:s + bs]] / v.sum(1)).sum()
    return tot / len(Y)


def save_bhtm(path, q):
    b = io.BytesIO()
    np.savez_compressed(b, **{k: np.asarray(v) for k, v in q.items()})
    open(path, "wb").write(b.getvalue())
    return hashlib.sha256(b.getvalue()).hexdigest()


def load_bhtm(path):
    raw = open(path, "rb").read()
    z = np.load(io.BytesIO(raw))
    q = {k: (int(z[k]) if z[k].ndim == 0 else z[k]) for k in z.files}
    q["id"] = hashlib.sha256(raw).hexdigest()
    return q


def main(argv):
    if len(argv) < 3 or argv[0] != "train":
        print(__doc__); return 1
    def opt(n, d, c=int):
        return c(argv[argv.index(n) + 1]) if n in argv else d
    msgs = read_texts(argv[1])
    TL, TE, TH = opt("--tl", 8), opt("--te", 16), opt("--th", 128)
    t = time.time()
    net = train_numpy(msgs, TL, TE, TH, epochs=opt("--epochs", 6))
    X, Y = samples(msgs[:2000], TL)
    q = quantize(net, X[:20000])
    print(f"float {net.bits(X, Y):.3f} bits/letter, whole numbers {int_bits(q, X, Y):.3f} (on the first 2,000 lines)")
    mid = save_bhtm(argv[2], q)
    print(f"saved {argv[2]} (id {mid[:16]}...) in {time.time() - t:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
