#!/usr/bin/env python3
"""bh_stack_library.py - Shio's picture library idea (notes §94, Oct 21): fill the whole BH stack library with
picture pieces and use them as shortcuts.

THE LIBRARY = A TREE OF STACKS (this is how the stacks get "combined"):
  1 primitive            31 entries   (31 one-stroke shapes)                     stack id costs about 5 bits
  2 primitives        + 930 entries   (31 x 30: the second can't repeat the first) about 10 bits
  3 primitives     + 26,970 entries   (31 x 30 x 29)                              about 15 bits
  total              27,931 entries
Order matters: the first primitive picks a big family of patterns, the second picks a smaller family inside it, the
third picks the exact pattern. So a short stack = a rough match, a longer stack = a sharper match, and every block
picks the stack length that pays (BH rule B3: use a library link only when it earns its keep).

Two ways to fill the same 27,931 slots (same ids, same tree):
  shapes   the real BH primitives drawn as 8x8 pictures; a stack = the shapes drawn on top of each other, the first
           stroke strongest (weights 1, 0.55, 0.3), so order matters ("pure BH")
  learned  a trainer sorts millions of real picture pieces into 31 groups, each group into 30, each of those into 29
           (tree k-means); every slot holds the average shape of its group ("learned texture patches named by stack ids")
Every entry is a unit-size pattern; a block also sends a size (gain, 16 steps) and a sign.

Library files (.bhl): npz with entries as int8 and a SHA-256 id, so a picture can link to one exact library
(BH Atom rule C1: declared library link by hash; a decoder without that library refuses).
"""
import hashlib
import io
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))

PRIMS = ["Circle", "Square", "Rhombus", "Hexagon", "Tri-Up", "Tri-Right", "Tri-Inv", "Tri-Left", "H-Line", "F-Slash",
         "B-Slash", "V-Line", "Dot", "Infinity", "Wave", "Spiral",
         "Tilde", "Right Angle", "Left Bracket", "Right Bracket", "Fork", "Double Line", "Vector Ray", "Vert-Infinity",
         "Cross", "Inverted Arch", "Chevron-Up", "Chevron-Down", "Zig-Zag", "Asterisk", "Crescent"]
assert len(PRIMS) == 31
WEIGHTS = (1.0, 0.55, 0.3)


# ------------------------------------------------------------------------------------------- stack ids
def stack_ids():
    """All 27,931 stacks in library order: depth 1, then depth 2, then depth 3. A stack = tuple of primitive numbers."""
    ids = [(a,) for a in range(31)]
    ids += [(a, b) for a in range(31) for b in range(31) if b != a]
    ids += [(a, b, c) for a in range(31) for b in range(31) if b != a for c in range(31) if c not in (a, b)]
    return ids


DEPTH_RANGES = {1: (0, 31), 2: (31, 961), 3: (961, 27931)}


def stack_name(sid):
    return " + ".join(PRIMS[p] for p in sid)


# ------------------------------------------------------------------------------------------- shapes
def _draw(name, S=64, w=6):
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    c, r = S / 2, S * 0.34

    def poly(pts, close=True):
        pts = [(x * S / 64, y * S / 64) for x, y in pts]
        if close:
            pts = pts + [pts[0]]
        d.line(pts, fill=255, width=w, joint="curve")

    def curve(fx, fy, t0, t1, n=200):
        pts = [(fx(t0 + (t1 - t0) * i / n), fy(t0 + (t1 - t0) * i / n)) for i in range(n + 1)]
        poly(pts, close=False)

    if name == "Circle":
        d.ellipse((12, 12, 52, 52), outline=255, width=w)
    elif name == "Square":
        d.rectangle((14, 14, 50, 50), outline=255, width=w)
    elif name == "Rhombus":
        poly([(32, 8), (56, 32), (32, 56), (8, 32)])
    elif name == "Hexagon":
        poly([(c + 23 * math.cos(math.pi / 3 * k), c + 23 * math.sin(math.pi / 3 * k)) for k in range(6)])
    elif name == "Tri-Up":
        poly([(32, 10), (54, 52), (10, 52)])
    elif name == "Tri-Right":
        poly([(12, 10), (54, 32), (12, 54)])
    elif name == "Tri-Inv":
        poly([(10, 12), (54, 12), (32, 54)])
    elif name == "Tri-Left":
        poly([(52, 10), (10, 32), (52, 54)])
    elif name == "H-Line":
        poly([(8, 32), (56, 32)], False)
    elif name == "F-Slash":
        poly([(12, 54), (52, 10)], False)
    elif name == "B-Slash":
        poly([(12, 10), (52, 54)], False)
    elif name == "V-Line":
        poly([(32, 8), (32, 56)], False)
    elif name == "Dot":
        d.ellipse((25, 25, 39, 39), fill=255)
    elif name == "Infinity":
        curve(lambda t: 32 + 22 * math.cos(t) / (1 + math.sin(t) ** 2),
              lambda t: 32 + 22 * math.sin(t) * math.cos(t) / (1 + math.sin(t) ** 2), 0, 2 * math.pi)
    elif name == "Vert-Infinity":
        curve(lambda t: 32 + 22 * math.sin(t) * math.cos(t) / (1 + math.sin(t) ** 2),
              lambda t: 32 + 22 * math.cos(t) / (1 + math.sin(t) ** 2), 0, 2 * math.pi)
    elif name == "Wave":
        curve(lambda t: 6 + 52 * t, lambda t: 32 - 12 * math.sin(4 * math.pi * t), 0, 1)
    elif name == "Tilde":
        curve(lambda t: 16 + 32 * t, lambda t: 32 - 6 * math.sin(2 * math.pi * t), 0, 1)
    elif name == "Spiral":
        curve(lambda t: 32 + 2.6 * t * math.cos(t), lambda t: 32 + 2.6 * t * math.sin(t), 0, 3.0 * math.pi)
    elif name == "Right Angle":
        poly([(16, 12), (16, 52), (52, 52)], False)
    elif name == "Left Bracket":
        poly([(40, 10), (24, 10), (24, 54), (40, 54)], False)
    elif name == "Right Bracket":
        poly([(24, 10), (40, 10), (40, 54), (24, 54)], False)
    elif name == "Fork":
        poly([(32, 56), (32, 32)], False); poly([(32, 32), (14, 10)], False); poly([(32, 32), (50, 10)], False)
    elif name == "Double Line":
        poly([(8, 24), (56, 24)], False); poly([(8, 40), (56, 40)], False)
    elif name == "Vector Ray":
        poly([(8, 32), (52, 32)], False); poly([(40, 20), (54, 32), (40, 44)], False)
    elif name == "Cross":
        poly([(32, 8), (32, 56)], False); poly([(8, 32), (56, 32)], False)
    elif name == "Inverted Arch":
        d.arc((12, 4, 52, 52), 0, 180, fill=255, width=w)          # U shape
    elif name == "Crescent":
        d.arc((12, 12, 52, 60), 180, 360, fill=255, width=w)       # arch (the flip of the Inverted Arch)
    elif name == "Chevron-Up":
        poly([(10, 44), (32, 18), (54, 44)], False)
    elif name == "Chevron-Down":
        poly([(10, 20), (32, 46), (54, 20)], False)
    elif name == "Zig-Zag":
        poly([(6, 20), (19, 44), (32, 20), (45, 44), (58, 20)], False)
    elif name == "Asterisk":
        poly([(32, 8), (32, 56)], False); poly([(12, 20), (52, 44)], False); poly([(12, 44), (52, 20)], False)
    else:
        raise ValueError(name)
    return im


def primitive_patterns(n=8):
    out = []
    for name in PRIMS:
        a = np.asarray(_draw(name).resize((n, n), Image.BOX), np.float64) / 255.0
        out.append(a.ravel())
    return np.array(out)


def _unit(E):
    E = E - E.mean(axis=1, keepdims=True)
    nr = np.linalg.norm(E, axis=1, keepdims=True)
    return (E / np.maximum(nr, 1e-9)).astype(np.float32)


def shapes_library(n=8):
    """27,931 entries: the stacks drawn on top of each other (first stroke strongest). Unit size, zero average."""
    P = primitive_patterns(n)
    P = P - P.mean(axis=1, keepdims=True)
    ent = []
    for sid in stack_ids():
        v = np.zeros(n * n)
        for k, p in enumerate(sid):
            v += WEIGHTS[k] * P[p]
        ent.append(v)
    return _unit(np.array(ent))


# ------------------------------------------------------------------------------------------- learned (tree k-means)
def _kmeans_signfree(X, K, iters=12, seed=0):
    """Spherical k-means where a pattern and its negative count as the same (the sign is sent separately).
    X: unit rows. Returns unit centroids (K, d) and labels."""
    rng = np.random.default_rng(seed)
    n = len(X)
    if n == 0:
        C = rng.standard_normal((K, X.shape[1])).astype(np.float32)
        return _unit(C), np.zeros(0, int)
    if n <= K:
        idx = np.concatenate([np.arange(n), rng.integers(0, n, K - n)])
        C = X[idx] + 0.05 * rng.standard_normal((K, X.shape[1])).astype(np.float32)
        return _unit(C), np.arange(n) % K
    # k-means++ style start (on |cos|)
    C = np.empty((K, X.shape[1]), np.float32)
    C[0] = X[rng.integers(n)]
    best = np.abs(X @ C[0])
    for k in range(1, K):
        p = np.maximum(1 - best ** 2, 0) + 1e-12
        C[k] = X[rng.choice(n, p=p / p.sum())]
        best = np.maximum(best, np.abs(X @ C[k]))
    lab = None
    for _ in range(iters):
        S = X @ C.T
        lab_new = np.abs(S).argmax(1)
        if lab is not None and (lab_new == lab).mean() > 0.999:
            lab = lab_new
            break
        lab = lab_new
        sgn = np.sign(S[np.arange(n), lab])[:, None]
        newC = np.zeros_like(C)
        np.add.at(newC, lab, sgn * X)
        empty = np.linalg.norm(newC, axis=1) < 1e-9
        if empty.any():
            newC[empty] = X[rng.integers(0, n, empty.sum())]
        C = (newC / np.linalg.norm(newC, axis=1, keepdims=True)).astype(np.float32)
    return C, lab


def learned_library(X, seed=0, log=print):
    """Tree k-means filling exactly the 27,931 stack slots. X: training pieces (rows, zero average)."""
    X = np.asarray(X, np.float32)
    X = X - X.mean(axis=1, keepdims=True)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    d = X.shape[1]
    ids = stack_ids()
    pos = {sid: i for i, sid in enumerate(ids)}
    E = np.zeros((len(ids), d), np.float32)
    C1, lab1 = _kmeans_signfree(X, 31, seed=seed)
    E[:31] = C1
    log(f"  level 1: 31 groups from {len(X):,} pieces")
    for a in range(31):
        Xa = X[lab1 == a]
        C2, lab2 = _kmeans_signfree(Xa, 30, seed=seed + 1 + a)
        kids = [b for b in range(31) if b != a]
        for j, b in enumerate(kids):
            E[pos[(a, b)]] = C2[j]
            Xab = Xa[lab2 == j] if len(Xa) else Xa
            C3, _ = _kmeans_signfree(Xab, 29, iters=8, seed=seed + 100 + 31 * a + b)
            gk = [c for c in range(31) if c not in (a, b)]
            for m, c in enumerate(gk):
                E[pos[(a, b, c)]] = C3[m]
    log("  levels 2 and 3 filled (930 + 26,970 slots)")
    return _unit(E)


# ------------------------------------------------------------------------------------------- files
def save_bhl(path, E, kind, n=8):
    q = np.clip(np.round(E * 127 / np.abs(E).max()), -127, 127).astype(np.int8)
    b = io.BytesIO()
    np.savez_compressed(b, entries=q, n=np.int32(n), kind=np.array(kind))
    open(path, "wb").write(b.getvalue())
    return hashlib.sha256(b.getvalue()).hexdigest()


def load_bhl(path):
    raw = open(path, "rb").read()
    z = np.load(io.BytesIO(raw))
    E = z["entries"].astype(np.float32)
    return _unit(E), str(z["kind"]), hashlib.sha256(raw).hexdigest()


# ------------------------------------------------------------------------------------------- search
def best_entries(R, E, depth_max=3, chunk=1024):
    """R: (nb, d) pieces to match. For each depth 1..depth_max: index and correlation of the best entry
    (best by |correlation|; the sign is sent). Returns idx (nb, D), corr (nb, D)."""
    R = np.asarray(R, np.float32)
    nb = len(R)
    idx = np.zeros((nb, depth_max), np.int64)
    cor = np.zeros((nb, depth_max), np.float32)
    for k in range(1, depth_max + 1):
        lo, hi = DEPTH_RANGES[k]
        Ek = E[lo:hi]
        for s in range(0, nb, chunk):
            S = R[s:s + chunk] @ Ek.T
            j = np.abs(S).argmax(1)
            idx[s:s + chunk, k - 1] = lo + j
            cor[s:s + chunk, k - 1] = S[np.arange(len(j)), j]
    return idx, cor


def draw_library_preview(path, E_shapes, E_learned):
    """A picture of some entries from both libraries."""
    ids = stack_ids()
    pick = [0, 1, 2, 4, 13, 14, 15, 28]
    rows = []
    for E in (E_shapes, E_learned):
        for depth in (1, 2, 3):
            lo, hi = DEPTH_RANGES[depth]
            sel = [lo + (p * 977) % (hi - lo) for p in pick] if depth > 1 else pick
            tiles = []
            for i in sel:
                t = E[i].reshape(8, 8)
                t = (t - t.min()) / max(t.max() - t.min(), 1e-9)
                tiles.append(np.kron(t, np.ones((8, 8))))
                tiles.append(np.ones((64, 6)))
            rows.append(np.hstack(tiles))
            rows.append(np.ones((6, rows[-1].shape[1])))
    img = (np.vstack(rows) * 255).astype(np.uint8)
    Image.fromarray(img).save(path)


if __name__ == "__main__":
    E = shapes_library()
    print(len(stack_ids()), E.shape, "e.g.", stack_name(stack_ids()[5000]))
