#!/usr/bin/env python3
"""
bh_plane32_test.py - the 32-bit "3D plane + edge" node for images.

One node = 32 bits:
    1 flag | 7 brightness | 5 tilt-right | 5 tilt-down | 5 edge angle | 4 edge spot | 5 edge jump
It draws a tilted flat surface (brightness as height) with one straight edge cutting through it.

Two ways to lay the nodes on a picture:
    FIXED  one node per 8x8 tile, always (exactly 0.5 bit per pixel)
    TREE   big tiles where the picture is calm (32x32, 16x16), small where it's busy (8x8, 4x4).
           1 extra bit per tile says "split or not". The tree is chosen to give the best picture per byte.

Compared with JPEG, WebP and AVIF on the same grayscale pictures (a Hubble deep-field crop and a real
screen capture of a code editor). Every BH result is decoded from the actual bits to prove it fits.
"""
import io
import lzma
import math
import time

import numpy as np
from PIL import Image

SIZES = (32, 16, 8, 4)
TILT = 8.0                                   # tilt levels: (i - 15) * 8 = -120 .. +120 across the tile
JUMPS = np.array([0, 6, 12, 20, 30, 42, 56, 72, 90, 110, 132, 156, 182, 210, 240, 255], float)
JUMP_LEVELS = np.concatenate([JUMPS, -JUMPS[1:]])          # 31 levels, index 0 = no edge


# ------------------------------------------------------------------ the shapes a node can draw
def basis(L):
    y, x = np.mgrid[0:L, 0:L].astype(float)
    c = (L - 1) / 2
    X, Y = (x - c) / L, (y - c) / L                          # tilt = total change across the tile
    masks = []
    for a in range(32):
        th = a * math.pi / 32
        proj = (x - c) * math.cos(th) + (y - c) * math.sin(th)
        for s in range(16):
            d = (s - 7.5) / 7.5 * (L / 2) * 0.95
            masks.append((proj > d).astype(float))
    return X.ravel(), Y.ravel(), np.array([m.ravel() for m in masks])


BASIS = {L: basis(L) for L in SIZES}


def q_tilt(v):
    return np.clip(np.rint(v / TILT) + 15, 0, 30)


def q_jump(v):
    return np.abs(v[..., None] - JUMP_LEVELS).argmin(-1)


def draw(L, br, tx, ty, edge, ji):
    """Rebuild tiles from node fields (all arrays of the same length)."""
    X, Y, M = BASIS[L]
    a = br * 2 + 1.0
    t1, t2 = (tx - 15) * TILT, (ty - 15) * TILT
    j = JUMP_LEVELS[ji]
    m = M[edge] if np.ndim(edge) else M[edge]
    return a[:, None] + t1[:, None] * X + t2[:, None] * Y + j[:, None] * m


def fit_level(img, L):
    """Best node for every LxL tile: returns fields and squared error per tile."""
    H, W = img.shape
    tiles = img.reshape(H // L, L, W // L, L).transpose(0, 2, 1, 3).reshape(-1, L * L)
    X, Y, M = BASIS[L]
    N = len(tiles)
    best = dict(sse=np.full(N, np.inf), br=np.zeros(N), tx=np.zeros(N), ty=np.zeros(N),
                edge=np.zeros(N, int), ji=np.zeros(N, int))
    for e in range(-1, len(M)):                              # -1 = plane only, no edge
        m = np.zeros(L * L) if e < 0 else M[e]
        A = np.stack([np.ones(L * L), X, Y, m], 1)
        p = tiles @ np.linalg.pinv(A).T                       # least-squares fit of all 4 numbers
        tx, ty = q_tilt(p[:, 1]), q_tilt(p[:, 2])
        ji = np.zeros(N, int) if e < 0 else q_jump(p[:, 3])
        j = JUMP_LEVELS[ji]
        rest = (tx - 15)[:, None] * TILT * X + (ty - 15)[:, None] * TILT * Y + j[:, None] * m
        br = np.clip(np.rint(((tiles - rest).mean(1) - 1) / 2), 0, 127)
        rec = br[:, None] * 2 + 1 + rest
        sse = ((np.clip(rec, 0, 255) - tiles) ** 2).sum(1)
        better = sse < best["sse"]
        for k, v in (("sse", sse), ("br", br), ("tx", tx), ("ty", ty), ("ji", ji)):
            best[k][better] = v[better]
        best["edge"][better] = max(e, 0)
    best["ji"][best["ji"] == 0] = 0
    grid = (H // L, W // L)
    return {k: v.reshape(grid) for k, v in best.items()}


# ------------------------------------------------------------------ bits
class Bits:
    def __init__(self, data=None):
        self.out, self.data, self.pos = [], data, 0

    def put(self, v, n):
        self.out.extend((int(v) >> (n - 1 - i)) & 1 for i in range(n))

    def get(self, n):
        v = 0
        for _ in range(n):
            v = (v << 1) | int(self.data[self.pos]); self.pos += 1
        return v

    def bytes(self):
        return np.packbits(np.array(self.out + [0] * (-len(self.out) % 8), np.uint8)).tobytes()


def put_node(b, f):
    b.put(0, 1); b.put(f["br"], 7); b.put(f["tx"], 5); b.put(f["ty"], 5)
    b.put(f["edge"] >> 4, 5); b.put(f["edge"] & 15, 4); b.put(f["ji"], 5)


def get_node(b):
    b.get(1)
    br, tx, ty, ea, es, ji = b.get(7), b.get(5), b.get(5), b.get(5), b.get(4), b.get(5)
    return br, tx, ty, ea * 16 + es, ji


# ------------------------------------------------------------------ tree: pick tile sizes by best picture per byte
def encode_tree(img, fits, lam, top=32, smallest=4):
    H, W = img.shape
    b = Bits()
    sizes = [s for s in SIZES if smallest <= s <= top]

    def cost(L, y, x):
        f = fits[L]
        i, k = y // L, x // L
        leaf = f["sse"][i, k] + lam * (32 + (L > smallest))
        if L == smallest:
            return leaf, None
        h = L // 2
        kids = [cost(h, y + dy, x + dx) for dy in (0, h) for dx in (0, h)]
        split = sum(c for c, _ in kids) + lam
        return (split, kids) if split < leaf else (leaf, None)

    def write(L, y, x, plan):
        f = fits[L]
        i, k = y // L, x // L
        if L > smallest:
            b.put(plan is not None, 1)
        if plan is None:
            put_node(b, {kk: f[kk][i, k] for kk in ("br", "tx", "ty", "edge", "ji")})
        else:
            h = L // 2
            for (dy, dx), (_, sub) in zip([(0, 0), (0, h), (h, 0), (h, h)], plan):
                write(h, y + dy, x + dx, sub)

    for y in range(0, H, top):
        for x in range(0, W, top):
            write(top, y, x, cost(top, y, x)[1])
    return b.bytes()


def decode_tree(data, H, W, top=32, smallest=4):
    b = Bits(np.unpackbits(np.frombuffer(data, np.uint8)))
    out = np.zeros((H, W))

    def read(L, y, x):
        if L > smallest and b.get(1):
            h = L // 2
            for dy, dx in [(0, 0), (0, h), (h, 0), (h, h)]:
                read(h, y + dy, x + dx)
            return
        br, tx, ty, e, ji = get_node(b)
        t = draw(L, np.array([br]), np.array([tx]), np.array([ty]), np.array([e]), np.array([ji]))
        out[y:y + L, x:x + L] = t.reshape(L, L)

    for y in range(0, H, top):
        for x in range(0, W, top):
            read(top, y, x)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ yardsticks
def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def ref(img, fmt, q):
    buf = io.BytesIO()
    src = Image.fromarray(img) if fmt == "JPEG" else Image.fromarray(np.stack([img] * 3, -1))
    kw = dict(quality=q)
    if fmt == "WEBP":
        kw["method"] = 6
    src.save(buf, fmt, **kw)
    dec = np.array(Image.open(io.BytesIO(buf.getvalue())).convert("L"))
    return len(buf.getvalue()), dec


def curve(img, fmt):
    return [(q,) + ref(img, fmt, q) for q in range(1, 101, 1 if fmt != "AVIF" else 2)]


def bytes_at(db, cur, img):
    ok = [n for q, n, d in cur if psnr(img, d) >= db]
    return min(ok) if ok else None


def closest_under(nbytes, cur):
    ok = [(n, d) for q, n, d in cur if n <= nbytes]
    return max(ok, key=lambda t: t[0]) if ok else min(((n, d) for q, n, d in cur), key=lambda t: t[0])


def images():
    from skimage import data, color
    hub = data.hubble_deep_field()[180:692, 250:762]
    space = np.rint(color.rgb2gray(hub) * 255).astype(np.uint8)
    scr = np.array(Image.open("screen_code.png").convert("L"))[0:512, 160:672]
    return {"space (Hubble)": space, "screen (code editor)": scr}


def main():
    t0 = time.time()
    rows, pics = [], {}
    for name, img in images().items():
        H, W = img.shape
        fits = {L: fit_level(img.astype(float), L) for L in SIZES}
        curves = {f: curve(img, f) for f in ("JPEG", "WEBP", "AVIF")}
        variants = []
        # FIXED: one node per 8x8 tile
        st = encode_tree(img, fits, 0, top=8, smallest=8)
        dec = decode_tree(st, H, W, top=8, smallest=8)
        variants.append(("FIXED 8x8 (one node per tile)", st, dec))
        variants.append(("FIXED + squeezer (xz)", lzma.compress(st, preset=9 | lzma.PRESET_EXTREME), dec))
        # TREE at several sizes
        for lam in (40, 150, 600, 2500):
            st = encode_tree(img, fits, lam)
            dec = decode_tree(st, H, W)
            variants.append((f"TREE (setting {lam})", st, dec))
        for vname, st, dec in variants:
            db = psnr(img, dec)
            worst = int(np.abs(img.astype(int) - dec.astype(int)).max())
            r = [name, vname, len(st), db, worst]
            for f in ("JPEG", "WEBP", "AVIF"):
                n = bytes_at(db, curves[f], img)
                r.append(len(st) / n if n else None)
            rows.append(r)
        # picture: TREE point closest to the FIXED size, JPEG and AVIF at that size
        tree = [v for v in variants if v[0].startswith("TREE")]
        pick = min(tree, key=lambda v: abs(len(v[1]) - 16384))
        nb = len(pick[1])
        jn, jd = closest_under(nb, curves["JPEG"])
        an, ad = closest_under(nb, curves["AVIF"])
        pics[name] = (img, [(f"BH 32-bit nodes  {nb:,} B", pick[2]), (f"JPEG  {jn:,} B", jd),
                            (f"AVIF  {an:,} B", ad)])
    # table
    out = ["32-bit '3D plane + edge' node vs JPEG / WebP / AVIF   (grayscale 512x512, decoded from real bits)", "",
           f"{'picture':<22}{'BH version':<32}{'bytes':>8}{'dB':>7}{'worst':>7} |{'vs JPEG':>9}{'vs WebP':>9}{'vs AVIF':>9}"]
    last = None
    for r in rows:
        if r[0] != last and last is not None:
            out.append("")
        last = r[0]
        cells = "".join(f"{x:>8.2f}x" if x else f"{'never':>9}" for x in r[5:])
        out.append(f"{r[0]:<22}{r[1]:<32}{r[2]:>8,}{r[3]:>7.2f}{r[4]:>7} |{cells}")
    out += ["", "vs JPEG = BH bytes / bytes JPEG needs for the same quality (dB). Below 1.00x = BH is smaller.",
            "worst = the biggest error on any single pixel (0-255).", f"({time.time() - t0:.0f} s)"]
    open("bh_plane32_results.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    np.save("pics.npy", np.array([pics], dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
