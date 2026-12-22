#!/usr/bin/env python3
"""
bhg_shapes_test.py - which cell shape saves the most bytes?

Every contender draws the picture out of flat-colored pieces. Each color costs
one 2-byte BH node (16 bits). Shape information costs extra bits, counted below.

  squares    quadtree of squares (what BHG uses now)
             cost: 1 split bit per square + 1 color per leaf
  triangles  same quadtree, but a square (4x4 or bigger) may also be cut along a
             diagonal into 2 triangles, or along both diagonals into 4
             cost: + 2 bits "which cut" + 1 color per triangle
  wedges     same quadtree, but a square may be cut by ONE straight line at any of
             32 angles and 16 positions, one color each side
             cost: + 1 bit "cut or not" + 9 bits for the line + 2 colors
  polygons   a triangle mesh: points are placed where the detail is, the receiver
             connects them into triangles itself (Delaunay), each triangle gets
             one color. Any polygon = a few of these triangles.
             cost: 18 bits per point (its x,y) + 1 color per triangle

The encoder picks the cheapest option for every square by itself
(rate-distortion optimization: "is the better picture worth the extra bits?").
A dial (lambda) trades size for quality; sweeping it gives a size-vs-quality curve
for each shape. Then: how many bytes does each shape need for the SAME quality?

Images: curves test pattern, Hubble Deep Field crop, astronaut photo (512x512).
Needs bhg_hex_test.py (for the images) in the same folder.
Run: python3 bhg_shapes_test.py
"""
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import Delaunay

from bhg_hex_test import load_images

COLOR_BITS = 16
TOP = 5                                       # biggest square = 32 px
N_ANG, N_OFF = 32, 16
WEDGE_BITS = 9

# ---------------------------------------------------------------------------
# Masks for cutting an s x s square
# ---------------------------------------------------------------------------
def wedge_masks(s):
    c = (s - 1) / 2
    ys, xs = np.indices((s, s))
    out, keep = [], []
    rmax = s / np.sqrt(2)
    for a in range(N_ANG):
        t = np.pi * a / N_ANG
        for o in range(N_OFF):
            d = -rmax + (o + 0.5) * 2 * rmax / N_OFF
            m = ((xs - c) * np.cos(t) + (ys - c) * np.sin(t) - d) > 0
            out.append(m.ravel())
    M = np.array(out)
    n1 = M.sum(1)
    valid = (n1 > 0) & (n1 < s * s)
    return M, valid

def tri_regions(s):
    ys, xs = np.indices((s, s))
    A = (ys > xs).ravel()                      # diagonal "\" : 2 triangles
    B = (xs + ys > s - 1).ravel()              # diagonal "/" : 2 triangles
    X = (A.astype(int) * 2 + B.astype(int))    # both diagonals: 4 triangles
    return A, B, X

# ---------------------------------------------------------------------------
# Error of the best 2-color split, for every block at once
# ---------------------------------------------------------------------------
def split2_sse(X, sumsq, S, masks, valid):
    nb, n, _ = X.shape
    Mf = masks.astype(np.float64)
    n1 = Mf.sum(1)
    n2 = n - n1
    best = np.full(nb, np.inf)
    arg = np.zeros(nb, np.int64)
    for i in range(0, nb, 2048):
        Xc = X[i:i + 2048]
        S1 = np.einsum("bnc,mn->bmc", Xc, Mf)                   # (b, m, 3)
        S2 = S[i:i + 2048, None, :] - S1
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = (S1 ** 2).sum(-1) / n1 + (S2 ** 2).sum(-1) / n2
        gain[:, ~valid] = -np.inf
        j = gain.argmax(1)
        best[i:i + 2048] = sumsq[i:i + 2048] - gain[np.arange(len(j)), j]
        arg[i:i + 2048] = j
    return np.maximum(best, 0), arg

def regions_sse(X, sumsq, labels, k):
    oh = np.stack([(labels == r) for r in range(k)]).astype(np.float64)   # (k, n)
    nk = oh.sum(1)
    Sk = np.einsum("bnc,kn->bkc", X, oh)
    return np.maximum(sumsq - ((Sk ** 2).sum(-1) / nk).sum(1), 0)

# ---------------------------------------------------------------------------
# Quadtree with rate-distortion choice per square
# ---------------------------------------------------------------------------
def level_options(img, method):
    """Per level: list of (D, R, kind, param) arrays for every block."""
    H, W, _ = img.shape
    out = {}
    for l in range(TOP + 1):
        s = 1 << l
        X = img.reshape(H // s, s, W // s, s, 3).transpose(0, 2, 1, 3, 4).reshape(-1, s * s, 3)
        sumsq = (X ** 2).sum((1, 2))
        S = X.sum(1)
        flatD = np.maximum(sumsq - (S ** 2).sum(-1) / (s * s), 0)
        opts = [(flatD, np.full(len(flatD), COLOR_BITS), 0, np.zeros(len(flatD), int))]
        if s >= 4 and method == "triangles":
            A, B, Xr = tri_regions(s)
            dA = regions_sse(X, sumsq, A.astype(int), 2)
            dB = regions_sse(X, sumsq, B.astype(int), 2)
            dX = regions_sse(X, sumsq, Xr, 4)
            nb = len(flatD)
            opts = [(flatD, np.full(nb, COLOR_BITS + 2), 0, np.zeros(nb, int)),
                    (dA, np.full(nb, 2 * COLOR_BITS + 2), 1, np.zeros(nb, int)),
                    (dB, np.full(nb, 2 * COLOR_BITS + 2), 2, np.zeros(nb, int)),
                    (dX, np.full(nb, 4 * COLOR_BITS + 2), 3, np.zeros(nb, int))]
        if s >= 4 and method == "wedges":
            M, valid = wedge_masks(s)
            dW, arg = split2_sse(X, sumsq, S, M, valid)
            nb = len(flatD)
            opts = [(flatD, np.full(nb, COLOR_BITS + 1), 0, np.zeros(nb, int)),
                    (dW, np.full(nb, 2 * COLOR_BITS + 1 + WEDGE_BITS), 4, arg)]
        out[l] = (opts, (H // s, W // s))
    return out

def rd_tree(opts, lam):
    """Bottom-up: each square keeps the cheapest of (its best leaf option) vs (split into 4)."""
    J, choice = {}, {}
    for l in range(TOP + 1):
        o, (h, w) = opts[l]
        costs = np.stack([D + lam * R for D, R, _, _ in o])
        k = costs.argmin(0)
        Jleaf = costs[k, np.arange(costs.shape[1])]
        if l == 0:
            J[l], choice[l] = Jleaf.reshape(h, w), (np.zeros((h, w), bool), k.reshape(h, w))
            continue
        Jleaf = Jleaf.reshape(h, w) + lam * 1                      # split flag bit
        Jc = J[l - 1].reshape(h, 2, w, 2).sum((1, 3)) + lam * 1
        split = Jc < Jleaf
        J[l] = np.where(split, Jc, Jleaf)
        choice[l] = (split, k.reshape(h, w))
    return choice

def tally(opts, choice, H, W):
    D = R = 0.0
    active = np.ones((H >> TOP, W >> TOP), bool)
    leaves = []
    for l in range(TOP, -1, -1):
        split, k = choice[l]
        o, (h, w) = opts[l]
        if l > 0:
            R += active.sum()                                       # split flag bits
        leaf = active & ~split
        idx = np.flatnonzero(leaf.ravel())
        kk = k.ravel()[idx]
        for j, (Dj, Rj, kind, param) in enumerate(o):
            sel = idx[kk == j]
            D += Dj[sel].sum(); R += Rj[sel].sum()
            leaves += [(l, i, kind, param[i]) for i in sel]
        active = np.repeat(np.repeat(active & split, 2, 0), 2, 1)
    return D, R, leaves

def render(img, leaves):
    H, W, _ = img.shape
    out = np.zeros_like(img)
    cache = {}
    for l, i, kind, param in leaves:
        s = 1 << l
        by, bx = divmod(i, W // s)
        blk = img[by * s:(by + 1) * s, bx * s:(bx + 1) * s].reshape(-1, 3)
        if kind == 0:
            lab = np.zeros(s * s, int)
        elif kind in (1, 2, 3):
            A, B, Xr = cache.setdefault(("t", s), tri_regions(s))
            lab = {1: A.astype(int), 2: B.astype(int), 3: Xr}[kind]
        else:
            M, _ = cache.setdefault(("w", s), wedge_masks(s))
            lab = M[param].astype(int)
        res = np.zeros_like(blk)
        for r in np.unique(lab):
            res[lab == r] = blk[lab == r].mean(0)
        out[by * s:(by + 1) * s, bx * s:(bx + 1) * s] = res.reshape(s, s, 3)
    return out

# ---------------------------------------------------------------------------
# Polygon mesh (adaptive Delaunay triangles)
# ---------------------------------------------------------------------------
def mesh_curve(img, targets):
    H, W, _ = img.shape
    ys, xs = np.indices((H, W))
    pix = np.stack([ys.ravel(), xs.ravel()], -1).astype(float)
    flatimg = img.reshape(-1, 3)
    corners = np.array([[-0.5, -0.5], [-0.5, W - 0.5], [H - 0.5, -0.5], [H - 0.5, W - 0.5]])
    g = np.linspace(0, 1, 9)[1:-1]
    grid = np.array([[a * (H - 1), b * (W - 1)] for a in g for b in g])
    pts = np.vstack([corners, grid])
    results, ti = [], 0
    targets = sorted(targets)
    while ti < len(targets):
        tri = Delaunay(pts)
        sid = tri.find_simplex(pix)
        nT = len(tri.simplices)
        cnt = np.bincount(sid, minlength=nT)
        sums = np.stack([np.bincount(sid, flatimg[:, c], minlength=nT) for c in range(3)], -1)
        means = np.zeros_like(sums)
        used = cnt > 0
        means[used] = sums[used] / cnt[used, None]
        err = ((flatimg - means[sid]) ** 2).sum(1)
        V = len(pts) - 4
        bits = V * 18 + used.sum() * COLOR_BITS
        if V >= targets[ti]:
            results.append((bits / 8, err.sum(), means[sid].reshape(H, W, 3)))
            ti += 1
            continue
        tsse = np.bincount(sid, err, minlength=nT)
        k = max(8, int(0.12 * V))
        worst = np.argsort(tsse)[::-1][:k]
        worst = worst[tsse[worst] > 0]
        pick = err.copy()                                            # never re-pick an existing point
        vp = np.rint(pts).astype(int)
        ok = (vp[:, 0] >= 0) & (vp[:, 0] < H) & (vp[:, 1] >= 0) & (vp[:, 1] < W)
        pick[vp[ok, 0] * W + vp[ok, 1]] = -1
        order = np.lexsort((-pick, sid))                             # per triangle, worst pixel first
        tri_sorted = sid[order]
        uniq, first_idx = np.unique(tri_sorted, return_index=True)
        worst_pixel = np.full(nT, -1)
        worst_pixel[uniq] = order[first_idx]
        cand = worst_pixel[worst]
        new = pix[cand[cand >= 0]]
        before = len(pts)
        pts = np.unique(np.vstack([pts, new]), axis=0) if len(new) else pts
        if len(pts) == before:                                       # nothing left to add
            break
    return results

# ---------------------------------------------------------------------------
def psnr_from(D, H, W):
    return 10 * np.log10(255 ** 2 / (D / (H * W * 3)))

def bytes_at(db, curve):
    c = sorted(curve, key=lambda t: t[1])
    b = np.array([x[0] for x in c]); d = np.array([x[1] for x in c])
    if db < d.min() or db > d.max():
        return None
    return float(np.exp(np.interp(db, d, np.log(b))))

def main():
    t0 = time.time()
    ims = load_images()
    lams = [8000, 4000, 2000, 1000, 500, 250, 120, 60, 30]
    summary = {}
    for name, img in ims.items():
        H, W, _ = img.shape
        curves = {}
        for method in ("squares", "triangles", "wedges"):
            opts = level_options(img, method)
            pts = []
            for lam in lams:
                ch = rd_tree(opts, lam)
                D, R, leaves = tally(opts, ch, H, W)
                pts.append((R / 8, psnr_from(D, H, W)))
                if name == "curves" and method == "wedges" and lam == 1000:      # sanity: count == render
                    assert abs(psnr_from(((render(img, leaves) - img) ** 2).sum(), H, W) - pts[-1][1]) < 0.01
            curves[method] = pts
        mres = mesh_curve(img, [150, 300, 600, 1200, 2400, 4800, 9000])
        curves["polygons"] = [(b, psnr_from(D, H, W)) for b, D, _ in mres]
        print(f"=== {name} ===  (bytes -> dB)")
        for m, pts in curves.items():
            print(f"  {m:<10}" + "  ".join(f"{b / 1000:5.1f}K:{d:4.1f}" for b, d in sorted(pts)), flush=True)
        sq = sorted(curves["squares"], key=lambda t: t[1])
        targets = [sq[2][1], sq[4][1], sq[6][1]]
        summary[name] = {m: [bytes_at(t, curves[m]) for t in targets] for m in curves}
        summary[name]["_targets"] = targets
        if name == "curves":
            save_visual(img, ims, curves, mres)
        print()
    print("=== Bytes needed for the SAME quality, compared to squares (below 1.00 = saves bytes) ===")
    print(f"{'image':<8}{'quality':>9} | {'squares':>8}{'triangles':>10}{'wedges':>8}{'polygons':>10}")
    for name, s in summary.items():
        for i, t in enumerate(s["_targets"]):
            base = s["squares"][i]
            row = f"{name:<8}{t:>7.1f}dB | {base / 1000:>7.1f}K"
            for m in ("triangles", "wedges", "polygons"):
                v = s[m][i]
                row += f"{(v / base if v else float('nan')):>{10 if m != 'wedges' else 8}.2f}"
            print(row)
    print(f"\ntotal time {time.time() - t0:.0f} s")

def save_visual(img, ims, curves, mres, path="bhg_shapes_curves.png"):
    """Same budget (~8 KB) for each shape, crop of the curves pattern."""
    H, W, _ = img.shape
    target = 8000
    panels = [("Original", img)]
    for method in ("squares", "triangles", "wedges"):
        opts = level_options(img, method)
        best = None
        for lam in np.geomspace(20, 20000, 40):
            D, R, leaves = tally(opts, rd_tree(opts, lam), H, W)
            if best is None or abs(R / 8 - target) < abs(best[0] - target):
                best = (R / 8, leaves)
        panels.append((f"{method.capitalize()} {best[0] / 1000:.1f} KB", render(img, best[1])))
    b, D, rec = min(mres, key=lambda r: abs(r[0] - target))
    panels.append((f"Polygons {b / 1000:.1f} KB", rec))
    y0, x0, c, z = 120, 120, 150, 2
    pad, lab, cw = 8, 26, c * z
    canvas = Image.new("RGB", (3 * cw + 4 * pad, 2 * (cw + lab) + 3 * pad), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    for i, (t, im) in enumerate(panels):
        rr, cc = divmod(i, 3)
        x, y = pad + cc * (cw + pad), pad + rr * (cw + lab + pad)
        d.text((x, y + 3), t, fill=(20, 20, 20), font=font)
        crop = np.clip(np.rint(im[y0:y0 + c, x0:x0 + c]), 0, 255).astype(np.uint8)
        canvas.paste(Image.fromarray(crop).resize((cw, cw), Image.NEAREST), (x, y + lab))
    canvas.save(path)
    print(f"  (saved {path})")

if __name__ == "__main__":
    main()
