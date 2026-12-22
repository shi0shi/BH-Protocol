#!/usr/bin/env python3
"""
bhg_v8_overlay.py - the v5 photo codec + Shio's overlapping-grid layer.

How it works:
  1. OVERLAY LAYER  a second grid, shifted half a cell from the main grid, is sent
                    first: one color per cell (predicted from its neighbors, then
                    "Morse coded"). It is drawn at an opacity (alpha).
  2. MAIN LAYER     the normal v5 quadtree codes whatever the overlay didn't cover
                    (the picture minus the overlay).
  3. RECEIVER       draws overlay x alpha + main layer, then v5's reactive borders.

Two ways to draw the overlay layer:
  flat    each cell is one flat color (the literal overlapping-grid idea)
  smooth  colors blend between cell centers (no hard cell edges)

Compared with plain v5 at the same quality, using JPEG as the yardstick.
Needs bhg_v7_photo.py (and what it needs) in the same folder.
Run: python3 bhg_v8_overlay.py
"""
import struct
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator

import bhg_v7_photo as V
from bhg_v3_photo import Coder, Model, to_ycc, to_rgb, psnr, ref_curve

BASE = dict(V.CFG, WEDGE=False)                  # plain v5 settings

def overlay_layer(coder, H, W, T, ov, target=None):
    """Code (or decode) the shifted grid. Returns the drawn layer (H, W, 3) in YCC."""
    S, h, alpha, q = ov["cell"], ov["cell"] // 2, ov["alpha"], max(1.0, ov["q"] * T)
    rows, cols = (H + h + S - 1) // S, (W + h + S - 1) // S
    ys, xs = np.indices((H, W))
    cell = ((ys + h) // S) * cols + (xs + h) // S
    enc = target is not None
    if enc:
        n = rows * cols
        cnt = np.bincount(cell.ravel(), minlength=n)
        means = np.stack([np.bincount(cell.ravel(), target[..., k].ravel(), minlength=n) for k in range(3)], -1)
        means = means / np.maximum(cnt, 1)[:, None]
    vals = np.zeros((rows, cols, 3))
    models = [Model(64), Model(64), Model(64)]
    for r in range(rows):
        for c in range(cols):
            if r and c:
                pred = (vals[r - 1, c] + vals[r, c - 1]) / 2
            elif r:
                pred = vals[r - 1, c]
            elif c:
                pred = vals[r, c - 1]
            else:
                pred = np.array([128.0, 0.0, 0.0])
            for k in range(3):
                v = int(np.rint((means[r * cols + c, k] - pred[k]) / q)) if enc else None
                vals[r, c, k] = pred[k] + coder.integer(models[k], v) * q
    if ov["mode"] == "flat":
        layer = vals.reshape(-1, 3)[cell]
    else:
        yc, xc = np.arange(rows) * S - h + S / 2 - 0.5, np.arange(cols) * S - h + S / 2 - 0.5
        f = RegularGridInterpolator((yc, xc), vals, bounds_error=False, fill_value=None)
        layer = f(np.stack([ys.ravel(), xs.ravel()], -1)).reshape(H, W, 3)
    return alpha * layer

def encode(img_u8, T, ov):
    H, W, _ = img_u8.shape
    ycc = to_ycc(img_u8.astype(np.float64))
    c = Coder()
    lay = overlay_layer(c, H, W, T, ov, ycc) if ov else np.zeros_like(ycc)
    rest = ycc - lay
    plan = V.plan_tree(to_rgb(rest), rest, BASE["TREE"] * T, BASE["MIN_LEVEL"], False, 1.0)
    dec, leaves = V.run_codec(c, H, W, T, BASE, rest, plan)
    out = V.post(lay + dec, leaves, H, W, T, BASE)
    return struct.pack(">HHf", W, H, T) + c.finish(), out

def decode(stream, ov):
    W, H, T = struct.unpack(">HHf", stream[:8])
    c = Coder(np.unpackbits(np.frombuffer(stream[8:], np.uint8)))
    lay = overlay_layer(c, H, W, T, ov) if ov else np.zeros((H, W, 3))
    dec, leaves = V.run_codec(c, H, W, T, BASE)
    return V.post(lay + dec, leaves, H, W, T, BASE)

VARIANTS = {
    "v5 (no overlay)": None,
    "flat 16px, 50%": dict(cell=16, alpha=0.5, mode="flat", q=1.0),
    "flat 32px, 50%": dict(cell=32, alpha=0.5, mode="flat", q=1.0),
    "smooth 16px, 50%": dict(cell=16, alpha=0.5, mode="smooth", q=1.0),
    "smooth 16px, 100%": dict(cell=16, alpha=1.0, mode="smooth", q=1.0),
    "smooth 32px, 100%": dict(cell=32, alpha=1.0, mode="smooth", q=1.0),
}

def main():
    t0 = time.time()
    ims = V.images()
    ov = VARIANTS["flat 16px, 50%"]
    s, d = encode(ims["cat"], 8, ov)
    assert np.array_equal(decode(s, ov), d), "round trip failed"
    print("round trip OK\n")
    names = ("astronaut", "coffee", "cat", "hubble", "curves")
    jc = {n: ref_curve(ims[n], "JPEG") for n in names}
    print(f"{'variant':<20}" + "".join(f"{n:>11}" for n in names) + f"{'average':>10}")
    for label, ov in VARIANTS.items():
        rs = []
        for n in names:
            per = []
            for T in (8, 14):
                s, d = encode(ims[n], T, ov)
                per.append(len(s) / V.size_at(psnr(ims[n], to_rgb(d)), jc[n]))
            rs.append(np.mean(per))
        if label.startswith("v5"):
            base = rs
            print(f"{label:<20}" + "".join(f"{r:>10.2f}x" for r in rs) + f"{np.mean(rs):>9.2f}x   (vs JPEG)", flush=True)
        else:
            rel = [r / b for r, b in zip(rs, base)]
            print(f"{label:<20}" + "".join(f"{r:>10.3f} " for r in rel) + f"{np.mean(rel):>9.3f}    (vs v5)", flush=True)
    print("\nFirst row: v5 size vs JPEG at the same quality. Other rows: size vs v5 at the same quality "
          "(below 1.000 = the overlay helped).")
    print(f"total time {time.time() - t0:.0f} s")

if __name__ == "__main__":
    main()
