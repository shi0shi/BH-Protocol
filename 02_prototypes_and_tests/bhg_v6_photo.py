#!/usr/bin/env python3
"""
bhg_v6_photo.py - how big can one grid be? (auto-resolution test)

Same codec as v5 (tree, luma/chroma split, slopes, pattern stamps, prediction,
neighbor odds, reactive borders, adaptive arithmetic coder), but the biggest
grid (top block) can now be 16, 32, 64 or 128 pixels. The tree already picks
the resolution automatically: flat background gets big leaves, detail gets
small ones. Bigger top blocks let calm areas use even bigger leaves.

Reports, for each grid size: file size vs JPEG / WebP / AVIF at the same
quality, and how much of the picture ended up drawn by big leaves.
Also tests a low-resolution copy of the photo (256x256).

Needs bhg_v3_photo.py in the same folder.
Run: python3 bhg_v6_photo.py
"""
import struct
import time

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter

from bhg_v3_photo import Coder, Model, to_ycc, to_rgb, psnr, ref_curve, bytes_for, test_images

MAX_COEF = 1024                              # pattern stamps per leaf: lowest 1024 patterns max
_ZZ = {}

def zz_order(s):
    if s not in _ZZ:
        _ZZ[s] = sorted(((u, v) for u in range(s) for v in range(s)),
                        key=lambda p: (p[0] + p[1], p[0]))[:MAX_COEF]
    return _ZZ[s]

def plan_tree(ycc, T_tree, min_level, top):
    H, W, _ = ycc.shape
    active = np.ones((H >> top, W >> top), bool)
    leaf = {}
    for level in range(top, min_level - 1, -1):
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
        e = to_rgb(v - rec)
        rms = np.sqrt((e ** 2).mean(axis=(1, 3, 4)))
        lf = active & ((rms <= T_tree) | (level == min_level))
        leaf[level] = lf
        active = np.repeat(np.repeat(active & ~lf, 2, 0), 2, 1)
    return leaf

TOP = 5
ZORDER = ((0, 0), (0, 1), (1, 0), (1, 1))
DC, VERT, HORZ, BLEND, DIAG, MED = range(6)

CFG = dict(QY=1.0, QC=1.0, QG=1.0, QT=2.5, TREE=0.5, MIN_LEVEL=0, DZ=0.5,
           PRED="dc", MED=False, CTX=True, DEBLOCK=True, DB_A=2.0, DB_B=0.8, DB_TC=0.6, SMOOTH=0.1,
           TOP=6)

def size_at(db, curve):
    """Smallest size the other format needs to reach `db`, interpolated between its settings."""
    pts = sorted(curve, key=lambda t: t[1])
    env, best = [], float("inf")
    for b, p in reversed(pts):                   # cheapest file reaching at least p dB
        best = min(best, b)
        env.append((p, best))
    env.reverse()
    ps = np.array([p for p, _ in env]); bs = np.array([b for _, b in env])
    if db > ps[-1]:
        return None
    return float(np.exp(np.interp(db, ps, np.log(bs))))

def run_codec(coder, H, W, T, cfg, ycc=None, leaf=None):
    TOP = cfg.get("TOP", 5)
    qY, qC = max(1.0, cfg["QY"] * T), max(2.0, cfg["QC"] * T)
    qG, qT = max(1.0, cfg["QG"] * T), max(1.0, cfg["QT"] * T)
    ml, enc, use_ctx = cfg["MIN_LEVEL"], ycc is not None, cfg["CTX"]
    dec = np.zeros((H, W, 3))
    act = np.zeros((H, W), np.int8)            # how busy each finished leaf was
    lvl = np.full((H, W), 9, np.int8)          # size of each finished leaf
    leaves, nc = [], (3 if use_ctx else 1)
    m_split = {(l, c): Model(2) for l in range(ml + 1, TOP + 1) for c in range(nc)}
    m_mode = {l: Model(5) for l in range(TOP + 1)}
    m_Y = {(l, c): Model(64) for l in range(TOP + 1) for c in range(nc)}
    m_C = {l: Model(64) for l in range(TOP + 1)}
    m_G = {l: Model(64) for l in range(2, TOP + 1)}
    m_last = {(l, c): Model(64) for l in range(2, TOP + 1) for c in range(nc)}
    m_coef = {(l, b, c): Model(64) for l in range(2, TOP + 1) for b in range(4) for c in range(2)}

    def ctx_busy(y, x):
        if not use_ctx:
            return 0
        return int(min(2, (act[y - 1, x] if y > 0 else 0) + (act[y, x - 1] if x > 0 else 0)))

    def ctx_split(level, y, x):
        if not use_ctx:
            return 0
        return int(y > 0 and lvl[y - 1, x] < level) + int(x > 0 and lvl[y, x - 1] < level)

    def predict(mode, y, x, s):
        Tn = dec[y - 1, x:x + s] if y > 0 else None
        Ln = dec[y:y + s, x - 1] if x > 0 else None
        parts = [p.mean(axis=0) for p in (Tn, Ln) if p is not None]
        dc = np.mean(parts, axis=0) if parts else np.array([128.0, 0.0, 0.0])
        if mode == VERT and Tn is not None:
            return np.repeat(Tn[None], s, 0)
        if mode == HORZ and Ln is not None:
            return np.repeat(Ln[:, None], s, 1)
        if mode == BLEND and Tn is not None and Ln is not None:
            return (Tn[None] + Ln[:, None]) / 2
        if mode == MED:                          # JPEG-LS "edge detector" for 1-pixel leaves
            a, b, c = dec[y, x - 1], dec[y - 1, x], dec[y - 1, x - 1]
            return np.where(c >= np.maximum(a, b), np.minimum(a, b),
                            np.where(c <= np.minimum(a, b), np.maximum(a, b), a + b - c))[None, None]
        if mode == DIAG and Tn is not None and Ln is not None:
            ref = np.concatenate([Ln[::-1], dec[y - 1, x - 1][None], Tn])
            ii, jj = np.indices((s, s))
            return ref[s + jj - ii]
        return np.broadcast_to(dc, (s, s, 3)).copy()

    def derive(y, x, s):
        """Zero-bit direction: read the edges in the already-drawn neighbors."""
        if y == 0 and x == 0:
            return DC
        if x == 0:
            return VERT
        if y == 0:
            return HORZ
        if y < 2 or x < 2:
            return BLEND
        cv = np.abs(dec[y - 1, x:x + s, 0] - dec[y - 2, x:x + s, 0]).mean()   # does the top continue down?
        ch = np.abs(dec[y:y + s, x - 1, 0] - dec[y:y + s, x - 2, 0]).mean()   # does the left continue across?
        if cv < 0.6 * ch:
            return VERT
        if ch < 0.6 * cv:
            return HORZ
        return BLEND

    def rec(level, y, x):
        s = 1 << level
        split = 0
        if level > ml:
            split = coder.symbol(m_split[(level, ctx_split(level, y, x))],
                                 None if not enc else int(not leaf[level][y >> level, x >> level]))
        if split:
            h = s // 2
            for dy, dx in ZORDER:
                rec(level - 1, y + dy * h, x + dx * h)
            return
        blk = ycc[y:y + s, x:x + s] if enc else None
        if cfg["PRED"] == "dc" and not (cfg.get("MED") and s == 1 and y > 0 and x > 0):
            mode = DC
        elif cfg["PRED"] == "dcm" and not (s == 1 and y > 0 and x > 0):
            mode = DC
        elif s == 1 and y > 0 and x > 0 and cfg.get("MED", True):
            mode = MED                           # zero bits: neighbors decide
        elif cfg["PRED"] == "derive" or s <= 2:
            mode = derive(y, x, s)
        else:                                    # signaled: encoder tries all 5, sends the best
            best = None
            if enc:
                errs = []
                for m in range(5):
                    r = blk - predict(m, y, x, s)
                    r = r - r.reshape(-1, 3).mean(axis=0)
                    errs.append((r[..., 0] ** 2).sum() + 0.5 * (r[..., 1:] ** 2).sum())
                best = int(np.argmin(errs))
            mode = coder.symbol(m_mode[level], best)
        P = predict(mode, y, x, s)
        c = ctx_busy(y, x)
        if enc:
            dm = (blk - P).reshape(-1, 3).mean(axis=0)
        rY = coder.integer(m_Y[(level, c)], int(np.rint(dm[0] / qY)) if enc else None)
        rCo = coder.integer(m_C[level], int(np.rint(dm[1] / qC)) if enc else None)
        rCg = coder.integer(m_C[level], int(np.rint(dm[2] / qC)) if enc else None)
        out = P.copy()
        out[..., 0] += rY * qY
        out[..., 1] += rCo * qC
        out[..., 2] += rCg * qC
        kx = ky = last = 0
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
            zz = zz_order(s)
            if enc:
                C = dctn(blk[..., 0] - out[..., 0], norm="ortho")
                q = [int(np.clip(np.sign(C[a, b]) * np.floor(abs(C[a, b]) / qT + cfg["DZ"]), -1900, 1900))
                     for a, b in zz]
                nz = [i for i, v in enumerate(q) if v]
                last = nz[-1] + 1 if nz else 0
            last = coder.integer(m_last[(level, c)], last if enc else None)
            if last:
                coefs = np.zeros((s, s))
                for i in range(last):
                    band = 0 if i < 3 else 1 if i < 10 else 2 if i < 36 else 3
                    val = coder.integer(m_coef[(level, band, min(c, 1))], q[i] if enc else None)
                    a, b = zz[i]
                    coefs[a, b] = val * qT
                out[..., 0] += idctn(coefs, norm="ortho")
        dec[y:y + s, x:x + s] = out
        act[y:y + s, x:x + s] = min(2, abs(rY) + int(last > 0) + int(bool(kx or ky)))
        lvl[y:y + s, x:x + s] = level
        leaves.append((level, y, x))

    for by in range(H >> TOP):
        for bx in range(W >> TOP):
            rec(TOP, by << TOP, bx << TOP)
    return dec, leaves

# ---------------------------------------------------------------------------
# Reactive borders (adaptive deblocking) + optional feather
# ---------------------------------------------------------------------------
def _deblock_cols(img, ids, lv, a, b, tc):
    Wd = img.shape[1]
    E = (ids[:, 1:] != ids[:, :-1]) & (lv[:, 1:] >= 2) & (lv[:, :-1] >= 2)
    E = E[:, 1:Wd - 2]
    p1, p0, q0, q1 = img[:, 0:Wd - 3], img[:, 1:Wd - 2], img[:, 2:Wd - 1], img[:, 3:Wd]
    ok = E & (np.abs(p0 - q0) < a) & (np.abs(p1 - p0) < b) & (np.abs(q1 - q0) < b)
    d = np.clip(((q0 - p0) * 4 + (p1 - q1)) / 8, -tc, tc) * ok
    delta = np.zeros_like(img)
    delta[:, 1:Wd - 2] += d
    delta[:, 2:Wd - 1] -= d
    return img + delta

def post(dec, leaves, H, W, T, cfg):
    out = dec
    if cfg["DEBLOCK"]:
        ids = np.zeros((H, W), np.int32)
        lv = np.zeros((H, W), np.int8)
        for i, (l, y, x) in enumerate(leaves):
            s = 1 << l
            ids[y:y + s, x:x + s] = i
            lv[y:y + s, x:x + s] = l
        qY, qC = max(1.0, cfg["QY"] * T), max(2.0, cfg["QC"] * T)
        out = dec.copy()
        for ch, q in ((0, qY), (1, qC), (2, qC)):
            a, b, tc = cfg["DB_A"] * q, cfg["DB_B"] * q, cfg["DB_TC"] * q
            out[..., ch] = _deblock_cols(out[..., ch], ids, lv, a, b, tc)
            out[..., ch] = _deblock_cols(out[..., ch].T, ids.T, lv.T, a, b, tc).T
    if cfg["SMOOTH"]:
        num, den = np.zeros((H, W, 3)), np.zeros((H, W))
        by_level = {}
        for l, y, x in leaves:
            by_level.setdefault(l, []).append((y, x))
        for l, pos in by_level.items():
            s = 1 << l
            m = np.zeros((H, W))
            for y, x in pos:
                m[y:y + s, x:x + s] = 1
            den += gaussian_filter(m, cfg["SMOOTH"] * s, mode="nearest")
            for ch in range(3):
                num[..., ch] += gaussian_filter(out[..., ch] * m, cfg["SMOOTH"] * s, mode="nearest")
        out = num / np.maximum(den, 1e-9)[..., None]
    return out

LAST_LEAVES = []

def encode(img_u8, T, cfg=CFG):
    H, W, _ = img_u8.shape
    top = cfg.get("TOP", 5)
    ycc = to_ycc(img_u8.astype(np.float64))
    leaf = plan_tree(ycc, cfg["TREE"] * T, cfg["MIN_LEVEL"], top)
    c = Coder()
    dec, leaves = run_codec(c, H, W, T, cfg, ycc, leaf)
    LAST_LEAVES[:] = leaves
    return struct.pack(">HHfB", W, H, T, top) + c.finish(), post(dec, leaves, H, W, T, cfg)

def decode(stream, cfg=CFG):
    W, H, T, top = struct.unpack(">HHfB", stream[:9])
    cfg = dict(cfg, TOP=top)
    bits = np.unpackbits(np.frombuffer(stream[9:], np.uint8))
    dec, leaves = run_codec(Coder(bits), H, W, T, cfg)
    return post(dec, leaves, H, W, T, cfg)

def grid_images():
    from skimage import data
    from PIL import Image
    a = data.astronaut()
    ims = {"astronaut": a, "coffee": data.coffee()[:384, :512], "cat": data.chelsea()[:256, :384],
           "astro 256px": np.array(Image.fromarray(a).resize((256, 256), Image.LANCZOS))}
    return {k: np.ascontiguousarray(v) for k, v in ims.items()}

def coverage(leaves, H, W):
    area = {}
    for l, y, x in leaves:
        area[1 << l] = area.get(1 << l, 0) + (1 << l) ** 2
    return {s: a / (H * W) for s, a in area.items()}

def main():
    t0 = time.time()
    ims = grid_images()
    st, d = encode(ims["astronaut"], 8, dict(CFG, TOP=7))
    assert np.array_equal(decode(st, CFG), d), "round trip failed"
    print("round trip OK (grid 128)\n")
    curves = {n: {f: ref_curve(im, f) for f in ("JPEG", "WEBP", "AVIF")} for n, im in ims.items()}
    for T in (8, 14):
        print(f"=== quality setting T={T} ===")
        print(f"{'image':<12}{'grid':>5}{'bytes':>8}{'dB':>6}{'vs JPEG':>9}{'vs WebP':>9}{'vs AVIF':>9}"
              f"{'big>=32':>9}{'big>=64':>9}{'biggest':>9}")
        for name, im in ims.items():
            H, W, _ = im.shape
            for top in (4, 5, 6, 7):
                st, d = encode(im, T, dict(CFG, TOP=top))
                db = psnr(im, to_rgb(d))
                cov = coverage(LAST_LEAVES, H, W)
                r = []
                for f in ("JPEG", "WEBP", "AVIF"):
                    b = size_at(db, curves[name][f])
                    r.append(f"{len(st) / b:>8.2f}x" if b else f"{'never':>9}")
                b32 = sum(v for s, v in cov.items() if s >= 32)
                b64 = sum(v for s, v in cov.items() if s >= 64)
                print(f"{name:<12}{1 << top:>5}{len(st):>8,}{db:>6.1f}" + "".join(r) +
                      f"{b32:>9.0%}{b64:>9.0%}{max(cov):>8}px", flush=True)
            print()
    print("big>=32 / big>=64 = share of the picture drawn by leaves at least 32 / 64 pixels wide")
    print(f"total time {time.time() - t0:.0f} s")

if __name__ == "__main__":
    main()
