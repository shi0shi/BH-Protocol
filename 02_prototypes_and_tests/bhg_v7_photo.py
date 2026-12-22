#!/usr/bin/env python3
"""
bhg_v7_photo.py - the v5 photo codec + wedge cells.

New: a square can be a WEDGE leaf - cut by one straight line (32 angles x 16
positions), one color on each side. The tree can now keep a big square whole
when its detail is just one edge, instead of splitting it into many small ones.

Wedge leaf on the wire (all through the adaptive "Morse code" coder):
  wedge flag | angle (5 bits worth) | position (4 bits worth) |
  side-A color (predicted from neighbors) | side-B color (as a difference from A) |
  pattern stamps for any leftover texture (same as normal leaves)

Everything else is v5: Z-order tree, brightness/color split, slopes, pattern
stamps, prediction, neighbor odds, reactive borders. The decoder rebuilds
the picture from the bytes alone (checked).

Needs bhg_v3_photo.py, bhg_v6_photo.py, bhg_shapes_test.py, bhg_hex_test.py.
Run: python3 bhg_v7_photo.py
"""
import struct
import time

import numpy as np
from scipy.fft import dctn, idctn

from bhg_v3_photo import Coder, Model, to_ycc, to_rgb, psnr, ref_curve, test_images
from bhg_v6_photo import zz_order, post as post_v6, size_at, ZORDER
from bhg_shapes_test import wedge_masks, split2_sse

TOP = 5
CFG = dict(QY=1.0, QC=1.0, QG=1.0, QT=2.5, TREE=0.5, MIN_LEVEL=0, DZ=0.5, CTX=True,
           DEBLOCK=True, DB_A=2.0, DB_B=0.8, DB_TC=0.6, SMOOTH=0.1, WEDGE=True, WK=0.7, WEDGE_FEATHER=2)
_MASKS = {}

def masks(s):
    if s not in _MASKS:
        _MASKS[s] = wedge_masks(s)
    return _MASKS[s]

# ---------------------------------------------------------------------------
# Tree planning: a square may stay whole if a slope fits it OR one wedge cut fits it
# ---------------------------------------------------------------------------
def plan_tree(img_rgb, ycc, T_tree, min_level, use_wedge, wk):
    H, W, _ = ycc.shape
    active = np.ones((H >> TOP, W >> TOP), bool)
    leaf, wedge, param = {}, {}, {}
    for level in range(TOP, min_level - 1, -1):
        s = 1 << level
        v = ycc.reshape(H // s, s, W // s, s, 3)
        mean = v.mean(axis=(1, 3))
        rec = np.broadcast_to(mean[:, None, :, None, :], v.shape).copy()
        if s >= 4:
            u = np.arange(s) - (s - 1) / 2
            den = s * (u ** 2).sum()
            Yb = v[..., 0]
            gx = (Yb * u[None, None, None, :]).sum(axis=(1, 3)) / den
            gy = (Yb * u[None, :, None, None]).sum(axis=(1, 3)) / den
            rec[..., 0] += gx[:, None, :, None] * u[None, None, None, :] + gy[:, None, :, None] * u[None, :, None, None]
        rms = np.sqrt((to_rgb(v - rec) ** 2).mean(axis=(1, 3, 4)))
        plane_ok = rms <= T_tree
        w_ok = np.zeros_like(plane_ok)
        par = np.zeros(plane_ok.shape, int)
        if use_wedge and s >= 4:
            X = img_rgb.reshape(H // s, s, W // s, s, 3).transpose(0, 2, 1, 3, 4).reshape(-1, s * s, 3)
            sse, arg = split2_sse(X, (X ** 2).sum((1, 2)), X.sum(1), *masks(s))
            rms_w = np.sqrt(sse / (s * s * 3)).reshape(plane_ok.shape)
            w_ok = (rms_w <= T_tree * wk) & ~plane_ok
            par = arg.reshape(plane_ok.shape)
        lf = active & (plane_ok | w_ok | (level == min_level))
        leaf[level], wedge[level], param[level] = lf, lf & w_ok, par
        active = np.repeat(np.repeat(active & ~lf, 2, 0), 2, 1)
    return leaf, wedge, param

# ---------------------------------------------------------------------------
# The codec (one traversal for encode and decode)
# ---------------------------------------------------------------------------
def run_codec(coder, H, W, T, cfg, ycc=None, plan=None):
    qY, qC = max(1.0, cfg["QY"] * T), max(2.0, cfg["QC"] * T)
    qG, qT = max(1.0, cfg["QG"] * T), max(1.0, cfg["QT"] * T)
    ml, enc, use_w = cfg["MIN_LEVEL"], ycc is not None, cfg["WEDGE"]
    leaf, wedge, param = plan if enc else (None, None, None)
    dec = np.zeros((H, W, 3))
    act = np.zeros((H, W), np.int8)
    lvl = np.full((H, W), 9, np.int8)
    leaves = []
    m_split = {(l, c): Model(2) for l in range(ml + 1, TOP + 1) for c in range(3)}
    m_Y = {(l, c): Model(64) for l in range(TOP + 1) for c in range(3)}
    m_C = {l: Model(64) for l in range(TOP + 1)}
    m_G = {l: Model(64) for l in range(2, TOP + 1)}
    m_last = {(l, c): Model(64) for l in range(2, TOP + 1) for c in range(3)}
    m_coef = {(l, b, c): Model(64) for l in range(2, TOP + 1) for b in range(4) for c in range(2)}
    m_w = {l: Model(2) for l in range(2, TOP + 1)}
    m_ang, m_off = Model(32), Model(16)
    m_wY, m_wC = {l: Model(64) for l in range(2, TOP + 1)}, {l: Model(64) for l in range(2, TOP + 1)}

    def ctx_busy(y, x):
        return int(min(2, (act[y - 1, x] if y > 0 else 0) + (act[y, x - 1] if x > 0 else 0)))

    def ctx_split(level, y, x):
        return int(y > 0 and lvl[y - 1, x] < level) + int(x > 0 and lvl[y, x - 1] < level)

    def dc_pred(y, x, s):
        parts = []
        if y > 0:
            parts.append(dec[y - 1, x:x + s].mean(axis=0))
        if x > 0:
            parts.append(dec[y:y + s, x - 1].mean(axis=0))
        return np.mean(parts, axis=0) if parts else np.array([128.0, 0.0, 0.0])

    def code_color(models_y, model_c, target, base, q_y, q_c):
        """Code a color as a quantized difference from `base`; returns the decoded color."""
        r = [None, None, None]
        if enc:
            d = target - base
            r = [int(np.rint(d[0] / q_y)), int(np.rint(d[1] / q_c)), int(np.rint(d[2] / q_c))]
        rY = coder.integer(models_y, r[0])
        rCo = coder.integer(model_c, r[1])
        rCg = coder.integer(model_c, r[2])
        return base + np.array([rY * q_y, rCo * q_c, rCg * q_c]), abs(rY)

    def rec(level, y, x):
        s = 1 << level
        if level > ml:
            split = coder.symbol(m_split[(level, ctx_split(level, y, x))],
                                 None if not enc else int(not leaf[level][y >> level, x >> level]))
            if split:
                h = s // 2
                for dy, dx in ZORDER:
                    rec(level - 1, y + dy * h, x + dx * h)
                return
        blk = ycc[y:y + s, x:x + s] if enc else None
        c = ctx_busy(y, x)
        p = dc_pred(y, x, s)
        is_w = 0
        if use_w and s >= 4:
            is_w = coder.symbol(m_w[level], int(wedge[level][y >> level, x >> level]) if enc else None)
        kx = ky = 0
        if is_w:
            pr = param[level][y >> level, x >> level] if enc else None
            ang = coder.symbol(m_ang, pr // 16 if enc else None)
            off = coder.symbol(m_off, pr % 16 if enc else None)
            mk = masks(s)[0][ang * 16 + off].reshape(s, s)
            colA = blk[~mk].mean(0) if enc else None
            colB = blk[mk].mean(0) if enc else None
            a, rY = code_color(m_Y[(level, c)], m_C[level], colA, p, qY, qC)
            b, _ = code_color(m_wY[level], m_wC[level], colB, a, qY, qC)
            out = np.where(mk[..., None], b, a)
        else:
            col, rY = code_color(m_Y[(level, c)], m_C[level], blk.reshape(-1, 3).mean(0) if enc else None,
                                 p, qY, qC)
            out = np.broadcast_to(col, (s, s, 3)).copy()
            if s >= 4:
                u = np.arange(s) - (s - 1) / 2
                if enc:
                    den = s * (u ** 2).sum()
                    r0 = blk[..., 0] - out[..., 0]
                    kx = int(np.rint((r0 * u[None, :]).sum() / den * s / qG))
                    ky = int(np.rint((r0 * u[:, None]).sum() / den * s / qG))
                kx = coder.integer(m_G[level], kx if enc else None)
                ky = coder.integer(m_G[level], ky if enc else None)
                out[..., 0] += (kx * qG / s) * u[None, :] + (ky * qG / s) * u[:, None]
        last = 0
        if s >= 4:
            zz = zz_order(s)
            if enc:
                C = dctn(blk[..., 0] - out[..., 0], norm="ortho")
                q = [int(np.clip(np.sign(C[a_, b_]) * np.floor(abs(C[a_, b_]) / qT + cfg["DZ"]), -1900, 1900))
                     for a_, b_ in zz]
                nz = [i for i, v in enumerate(q) if v]
                last = nz[-1] + 1 if nz else 0
            last = coder.integer(m_last[(level, c)], last if enc else None)
            if last:
                coefs = np.zeros((s, s))
                for i in range(last):
                    band = 0 if i < 3 else 1 if i < 10 else 2 if i < 36 else 3
                    val = coder.integer(m_coef[(level, band, min(c, 1))], q[i] if enc else None)
                    a_, b_ = zz[i]
                    coefs[a_, b_] = val * qT
                out[..., 0] += idctn(coefs, norm="ortho")
        dec[y:y + s, x:x + s] = out
        act[y:y + s, x:x + s] = min(2, rY + int(last > 0) + int(bool(kx or ky)) + is_w)
        lvl[y:y + s, x:x + s] = level
        leaves.append((level, y, x, bool(is_w)))

    for by in range(H >> TOP):
        for bx in range(W >> TOP):
            rec(TOP, by << TOP, bx << TOP)
    return dec, leaves

STATS = {}

def post(dec, leaves, H, W, T, cfg):
    """v5 post-processing (reactive borders + feather), but wedge leaves are feathered
    like small leaves so their sharp cut isn't blurred away."""
    plain = [(l, y, x) for l, y, x, w in leaves]
    if not cfg["SMOOTH"]:
        return post_v6(dec, plain, H, W, T, cfg)
    out = post_v6(dec, plain, H, W, T, dict(cfg, SMOOTH=0))
    from scipy.ndimage import gaussian_filter
    num, den = np.zeros((H, W, 3)), np.zeros((H, W))
    groups = {}
    for l, y, x, w in leaves:
        groups.setdefault((l, w), []).append((y, x))
    for (l, w), pos in groups.items():
        s = 1 << l
        m = np.zeros((H, W))
        for y, x in pos:
            m[y:y + s, x:x + s] = 1
        sig = cfg["SMOOTH"] * (min(s, cfg.get("WEDGE_FEATHER", 2)) if w else s)
        den += gaussian_filter(m, sig, mode="nearest")
        for ch in range(3):
            num[..., ch] += gaussian_filter(out[..., ch] * m, sig, mode="nearest")
    return num / np.maximum(den, 1e-9)[..., None]

def encode(img_u8, T, cfg=CFG):
    H, W, _ = img_u8.shape
    rgb = img_u8.astype(np.float64)
    ycc = to_ycc(rgb)
    plan = plan_tree(rgb, ycc, cfg["TREE"] * T, cfg["MIN_LEVEL"], cfg["WEDGE"], cfg["WK"])
    STATS["wedges"] = int(sum(w.sum() for w in plan[1].values()))
    STATS["leaves"] = int(sum(l.sum() for l in plan[0].values()))
    c = Coder()
    dec, leaves = run_codec(c, H, W, T, cfg, ycc, plan)
    return struct.pack(">HHf", W, H, T) + c.finish(), post(dec, leaves, H, W, T, cfg)

def decode(stream, cfg=CFG):
    W, H, T = struct.unpack(">HHf", stream[:8])
    dec, leaves = run_codec(Coder(np.unpackbits(np.frombuffer(stream[8:], np.uint8))), H, W, T, cfg)
    return post(dec, leaves, H, W, T, cfg)

# ---------------------------------------------------------------------------
def images():
    from bhg_hex_test import load_images
    ims = dict(test_images())
    extra = load_images()
    ims["hubble"] = np.clip(np.rint(extra["hubble"]), 0, 255).astype(np.uint8)
    ims["curves"] = np.clip(np.rint(extra["curves"]), 0, 255).astype(np.uint8)
    return ims

def main():
    t0 = time.time()
    ims = images()
    st, d = encode(ims["cat"], 8)
    assert np.array_equal(decode(st), d), "round trip failed"
    print("round trip OK\n")
    curves = {n: {f: ref_curve(im, f) for f in ("JPEG", "WEBP", "AVIF")} for n, im in ims.items()}
    print(f"{'image':<10}{'T':>4} | {'v5 bytes':>9}{'dB':>6} | {'v7 bytes':>9}{'dB':>6}{'wedges':>8} | "
          f"{'v7 / v5':>8} | {'v7 vs JPEG':>10}{'WebP':>7}{'AVIF':>7}")
    agg = {"v5": {f: [] for f in ("JPEG", "WEBP", "AVIF")}, "v7": {f: [] for f in ("JPEG", "WEBP", "AVIF")}}
    gain = []
    for name, im in ims.items():
        for T in (8, 14):
            res = {}
            for label, w in (("v5", False), ("v7", True)):
                s, d = encode(im, T, dict(CFG, WEDGE=w))
                res[label] = (len(s), psnr(im, to_rgb(d)), STATS["wedges"])
            # same-quality comparison between v5 and v7 via JPEG-style interpolation on a mini sweep
            row = f"{name:<10}{T:>4} | {res['v5'][0]:>9,}{res['v5'][1]:>6.1f} | {res['v7'][0]:>9,}{res['v7'][1]:>6.1f}{res['v7'][2]:>8,} |"
            ratios = {}
            for label in ("v5", "v7"):
                for f in ("JPEG", "WEBP", "AVIF"):
                    b = size_at(res[label][1], curves[name][f])
                    ratios[(label, f)] = res[label][0] / b if b else None
                    if b:
                        agg[label][f].append(res[label][0] / b)
            # v7 vs v5 at equal quality: compare each against JPEG (same yardstick)
            r5, r7 = ratios[("v5", "JPEG")], ratios[("v7", "JPEG")]
            vv = r7 / r5 if r5 and r7 else None
            if vv:
                gain.append(vv)
            fmt = lambda v: f"{v:.2f}x" if v else "n/a"
            row += f"{fmt(vv):>8} | {fmt(ratios[('v7', 'JPEG')]):>10}{fmt(ratios[('v7', 'WEBP')]):>7}{fmt(ratios[('v7', 'AVIF')]):>7}"
            print(row, flush=True)
        print()
    print("v7 / v5 = size at equal quality (measured through the JPEG yardstick); below 1.00x = wedges helped")
    for label in ("v5", "v7"):
        print(f"{label} average vs JPEG {np.mean(agg[label]['JPEG']):.2f}x   WebP {np.mean(agg[label]['WEBP']):.2f}x   "
              f"AVIF {np.mean(agg[label]['AVIF']):.2f}x")
    print(f"total time {time.time() - t0:.0f} s")

if __name__ == "__main__":
    main()
