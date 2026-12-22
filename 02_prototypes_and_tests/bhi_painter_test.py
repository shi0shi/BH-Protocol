#!/usr/bin/env python3
"""
bhi_painter_test.py - Super-Tiles + "Painter's Overwrite" vs a normal quadtree.

Both start the same way: big 128x128 Super-Tiles, each with one color + a 2-point
brightness slope. Then they fix the details differently:

  quadtree   if a block is wrong, split it into 4 and send a correction for ALL 4
             children (the good ones cost almost nothing, but they still cost a little)
  painter    check every block size (64, 32, 16, 8, 4, 2) everywhere; only the blocks
             that are wrong get a small patch painted on top. No forced splitting.

A patch = "add this color correction to everything under me". Same color coding, same
"Morse code" (adaptive arithmetic coder), same threshold for both. Compared at the same
quality (PSNR). Plain cells only, no reactive borders.
Run: python3 bhi_painter_test.py
"""
import numpy as np

import bhg_v7_photo as V
from bhg_v3_photo import Coder, Model, to_ycc, to_rgb, psnr

TILE, MIN = 128, 2
LEVELS = [64, 32, 16, 8, 4, 2]

def code(img_u8, T, method, stream=None):
    """Encode (stream=None) or decode (stream = bytes). Returns (bytes, picture)."""
    enc = stream is None
    H, W = img_u8.shape[:2]
    c = Coder() if enc else Coder(np.unpackbits(np.frombuffer(stream, np.uint8)))
    ycc = to_ycc(img_u8.astype(np.float64)) if enc else None
    can = np.zeros((H, W, 3))
    qY, qC = max(1.0, T), max(2.0, T)
    m_base, m_g = [Model(64) for _ in range(3)], Model(64)
    m_flag = {(s, k): Model(2) for s in LEVELS for k in range(2)}
    m_off = {(s, k): Model(64) for s in LEVELS for k in range(2)}
    thr = 0.5 * T
    painted = {}

    def wrong(y, x, s):
        e = to_rgb(ycc[y:y + s, x:x + s] - can[y:y + s, x:x + s])
        return np.sqrt((e ** 2).mean()) > thr

    def patch(y, x, s):
        d = (ycc[y:y + s, x:x + s] - can[y:y + s, x:x + s]).reshape(-1, 3).mean(0) if enc else None
        q = [int(np.rint(d[0] / qY)), int(np.rint(d[1] / qC)), int(np.rint(d[2] / qC))] if enc else [None] * 3
        r = [c.integer(m_off[(s, 0)], q[0]), c.integer(m_off[(s, 1)], q[1]), c.integer(m_off[(s, 1)], q[2])]
        can[y:y + s, x:x + s] += np.array([r[0] * qY, r[1] * qC, r[2] * qC])

    # 1. Super-Tiles: one color + a 2-point brightness slope each
    prev = np.array([128.0, 0, 0])
    u = np.arange(TILE) - (TILE - 1) / 2
    for y in range(0, H, TILE):
        for x in range(0, W, TILE):
            b = ycc[y:y + TILE, x:x + TILE] if enc else None
            m = b.reshape(-1, 3).mean(0) if enc else None
            col = np.array([prev[k] + c.integer(m_base[k], int(np.rint((m[k] - prev[k]) / (qY if k == 0 else qC))) if enc else None)
                            * (qY if k == 0 else qC) for k in range(3)])
            if enc:
                den = TILE * (u ** 2).sum()
                gx = int(np.rint(((b[..., 0] - m[0]) * u[None, :]).sum() / den * TILE / qY))
                gy = int(np.rint(((b[..., 0] - m[0]) * u[:, None]).sum() / den * TILE / qY))
            gx = c.integer(m_g, gx if enc else None)
            gy = c.integer(m_g, gy if enc else None)
            can[y:y + TILE, x:x + TILE] = col
            can[y:y + TILE, x:x + TILE, 0] += (gx * qY / TILE) * u[None, :] + (gy * qY / TILE) * u[:, None]
            prev = col

    # 2. details
    if method == "quadtree":
        def rec(y, x, s):
            if s <= MIN:
                return
            split = c.symbol(m_flag[(s // 2, 0)], int(wrong(y, x, s)) if enc else None)
            if split:
                h = s // 2
                for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    patch(y + dy * h, x + dx * h, h)
                for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    rec(y + dy * h, x + dx * h, h)
        for y in range(0, H, TILE):
            for x in range(0, W, TILE):
                rec(y, x, TILE)
    else:  # painter
        for s in LEVELS:
            for y in range(0, H, s):
                for x in range(0, W, s):
                    ctx = int(painted.get((2 * s, y - y % (2 * s), x - x % (2 * s)), 0)) if s < 64 else 0
                    p = c.symbol(m_flag[(s, ctx)], int(wrong(y, x, s)) if enc else None)
                    painted[(s, y, x)] = p
                    if p:
                        patch(y, x, s)
    out = np.clip(np.rint(to_rgb(can)), 0, 255)
    return (c.finish() if enc else stream), out

def curve(img, method, Ts=(2, 3, 5, 8, 12, 18, 26, 36)):
    pts = []
    for T in Ts:
        s, d = code(img, T, method)
        pts.append((len(s), psnr(img, d)))
    return pts

def bytes_at(db, pts):
    pts = sorted(pts, key=lambda t: t[1])
    ps, bs = np.array([p for _, p in pts]), np.array([b for b, _ in pts])
    if db < ps[0] or db > ps[-1]:
        return None
    return float(np.exp(np.interp(db, ps, np.log(bs))))

def main():
    ims = V.images()
    ims = {k: v[: v.shape[0] // TILE * TILE, : v.shape[1] // TILE * TILE] for k, v in ims.items()}
    s, d = code(ims["hubble"], 8, "painter")
    assert np.array_equal(code(ims["hubble"], 8, "painter", s)[1], d), "round trip failed"
    s, d = code(ims["hubble"], 8, "quadtree")
    assert np.array_equal(code(ims["hubble"], 8, "quadtree", s)[1], d), "round trip failed"
    print("round trip OK\n")
    # The same threshold T gives both methods the same quality (within 0.3 dB), so compare per T.
    Ts = (2, 5, 12, 26)
    print(f"{'image':<10}" + "".join(f" | T={T:<2} quadtree  painter    ratio" for T in Ts))
    for name, im in ims.items():
        q, p = curve(im, "quadtree", Ts), curve(im, "painter", Ts)
        print(f"{name:<10}" + "".join(f" | {a:>7,}B {b:>7,}B  {b / a:>5.2f}x" for (a, _), (b, _) in zip(q, p))
              + "   dB: " + " ".join(f"{qa:.1f}/{pa:.1f}" for (_, qa), (_, pa) in zip(q, p)), flush=True)
    print("\nratio = painter's bytes / quadtree's bytes (above 1.00 = painter is bigger)")

if __name__ == "__main__":
    main()
