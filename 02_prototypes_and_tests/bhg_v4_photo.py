#!/usr/bin/env python3
"""
bhg_v4_photo.py - BHG photos, round 4: pattern stamps + a texture layer.

New since v3 (everything from v3 is kept: implicit Z-order tree, luma/chroma
split, slopes, neighbor prediction, adaptive arithmetic "Morse" coder):

  PATTERN STAMPS  after the flat color + slope, each leaf (4x4 and bigger) can
                  add a few "pattern stamps" (fades, stripes, checkers of
                  different sizes) that rebuild the detail inside it.
                  Honest note: these patterns are the DCT, the same math JPEG
                  uses inside its 8x8 blocks. BHG uses them inside variable-size
                  leaves (4x4 up to 32x32).

  TEXTURE LAYER   your painting / game-layer idea: fine detail the encoder
                  couldn't afford is replaced by a generated grain texture on
                  its own layer. Every 16x16 area sends one 5-bit OPACITY value
                  saying how strongly to blend that layer in (same idea as
                  AV1's film grain synthesis).
                  It looks more natural but can't match the exact pixels, so
                  PSNR goes DOWN; SSIM (a "looks similar" score) is reported too.

Needs bhg_v3_photo.py in the same folder.
Run: python3 bhg_v4_photo.py
"""
import io
import struct
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, zoom
from skimage.metrics import structural_similarity

from bhg_v3_photo import (Coder, Model, to_ycc, to_rgb, psnr, ref_curve, bytes_for,
                          test_images, smooth)

TOP = 5
ZORDER = ((0, 0), (0, 1), (1, 0), (1, 1))
ZZ = {s: sorted(((u, v) for u in range(s) for v in range(s)), key=lambda p: (p[0] + p[1], p[0]))
      for s in (4, 8, 16, 32)}

# tunable settings (step sizes = ratio x T); tuned on astronaut + coffee, cat held out
CFG = dict(QY=1.0, QC=1.0, QG=1.0, QT=2.5, TREE=0.5, MIN_LEVEL=0, SMOOTH=0.1, DZ=0.5, CSMOOTH=0.0,
           GRAIN_K=0.0, GRAIN_BLOCK=16)

def plan_tree(ycc, T_tree, min_level):
    H, W, _ = ycc.shape
    active = np.ones((H >> TOP, W >> TOP), bool)
    leaf = {}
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
        e = to_rgb(v - rec)
        rms = np.sqrt((e ** 2).mean(axis=(1, 3, 4)))
        lf = active & ((rms <= T_tree) | (level == min_level))
        leaf[level] = lf
        active = np.repeat(np.repeat(active & ~lf, 2, 0), 2, 1)
    return leaf

def run_codec(coder, H, W, T, cfg, ycc=None, leaf=None):
    qY, qC = max(1.0, cfg["QY"] * T), max(2.0, cfg["QC"] * T)
    qG, qT = max(1.0, cfg["QG"] * T), max(1.0, cfg["QT"] * T)
    ml = cfg["MIN_LEVEL"]
    enc = ycc is not None
    dec = np.zeros((H, W, 3))
    leaves = []
    m_split = {l: Model(2) for l in range(ml + 1, TOP + 1)}
    m_Y = {l: Model(64) for l in range(TOP + 1)}
    m_C = {l: Model(64) for l in range(TOP + 1)}
    m_G = {l: Model(64) for l in range(2, TOP + 1)}
    m_last = {l: Model(64) for l in range(2, TOP + 1)}
    m_coef = {(l, b): Model(64) for l in range(2, TOP + 1) for b in range(4)}

    def predict(y, x, s):
        parts = []
        if y > 0:
            parts.append(dec[y - 1, x:x + s].mean(axis=0))
        if x > 0:
            parts.append(dec[y:y + s, x - 1].mean(axis=0))
        return np.mean(parts, axis=0) if parts else np.array([128.0, 0.0, 0.0])

    def rec(level, y, x):
        s = 1 << level
        split = 0
        if level > ml:
            split = coder.symbol(m_split[level], None if not enc else int(not leaf[level][y >> level, x >> level]))
        if split:
            h = s // 2
            for dy, dx in ZORDER:
                rec(level - 1, y + dy * h, x + dx * h)
            return
        p = predict(y, x, s)
        if enc:
            blk = ycc[y:y + s, x:x + s]
            mean = blk.reshape(-1, 3).mean(axis=0)
        rY = coder.integer(m_Y[level], int(np.rint((mean[0] - p[0]) / qY)) if enc else None)
        rCo = coder.integer(m_C[level], int(np.rint((mean[1] - p[1]) / qC)) if enc else None)
        rCg = coder.integer(m_C[level], int(np.rint((mean[2] - p[2]) / qC)) if enc else None)
        out = np.empty((s, s, 3))
        out[..., 0] = p[0] + rY * qY
        out[..., 1] = p[1] + rCo * qC
        out[..., 2] = p[2] + rCg * qC
        if s >= 4:
            u = np.arange(s) - (s - 1) / 2
            kx = ky = 0
            if enc:
                den = s * (u ** 2).sum()
                kx = int(np.rint((blk[..., 0] * u[None, :]).sum() / den * s / qG))
                ky = int(np.rint((blk[..., 0] * u[:, None]).sum() / den * s / qG))
            kx = coder.integer(m_G[level], kx if enc else None)
            ky = coder.integer(m_G[level], ky if enc else None)
            out[..., 0] += (kx * qG / s) * u[None, :] + (ky * qG / s) * u[:, None]
            # ---- pattern stamps on what's still missing ----
            zz = ZZ[s]
            if enc:
                C = dctn(blk[..., 0] - out[..., 0], norm="ortho")
                # deadzone rounding: small patterns round to zero more eagerly (DZ=0.5 = normal rounding)
                q = [int(np.clip(np.sign(C[a, b]) * np.floor(abs(C[a, b]) / qT + cfg["DZ"]), -1900, 1900))
                     for a, b in zz]
                nz = [i for i, v in enumerate(q) if v]
                last = nz[-1] + 1 if nz else 0
            last = coder.integer(m_last[level], last if enc else None)
            if last:
                coefs = np.zeros((s, s))
                for i in range(last):
                    band = 0 if i < 3 else 1 if i < 10 else 2 if i < 36 else 3
                    val = coder.integer(m_coef[(level, band)], q[i] if enc else None)
                    a, b = zz[i]
                    coefs[a, b] = val * qT
                out[..., 0] += idctn(coefs, norm="ortho")
        dec[y:y + s, x:x + s] = out
        leaves.append((level, y, x))

    for by in range(H >> TOP):
        for bx in range(W >> TOP):
            rec(TOP, by << TOP, bx << TOP)
    return dec, leaves

# ---------------------------------------------------------------------------
# Texture layer: deterministic grain + one 5-bit opacity per area
# ---------------------------------------------------------------------------
def grain_field(H, W):
    n = np.random.default_rng(20261015).standard_normal((H, W))
    n = gaussian_filter(n, 0.6)
    return n / n.std()

def opacity_map(op, H, W, blk):
    m = zoom(op.astype(float), blk, order=1)[:H, :W]       # smooth, no hard block edges
    return m

def stream_codec(coder, H, W, T, cfg, ycc=None, leaf=None):
    dec, leaves = run_codec(coder, H, W, T, cfg, ycc, leaf)
    base = smooth_cfg(dec, leaves, H, W, cfg)
    if cfg["GRAIN_K"]:
        blk = cfg["GRAIN_BLOCK"]
        hb, wb = H // blk, W // blk
        m_op = Model(32)
        op = np.zeros((hb, wb), int)
        if ycc is not None:
            lost = (ycc[..., 0] - base[..., 0]).reshape(hb, blk, wb, blk).std(axis=(1, 3))
            want = np.clip(np.rint(lost * cfg["GRAIN_K"]), 0, 31).astype(int)
        for i in range(hb):
            for j in range(wb):
                op[i, j] = coder.symbol(m_op, int(want[i, j]) if ycc is not None else None)
        base = base.copy()
        base[..., 0] += opacity_map(op, H, W, blk) * grain_field(H, W)
    return base

def smooth_cfg(dec, leaves, H, W, cfg):
    import bhg_v3_photo as v3
    old = v3.SMOOTH_K
    v3.SMOOTH_K = cfg["SMOOTH"]
    try:
        out = smooth(dec, leaves, H, W)
    finally:
        v3.SMOOTH_K = old
    if cfg.get("CSMOOTH"):                       # color changes slowly in photos: soften only color
        out = out.copy()
        for ch in (1, 2):
            out[..., ch] = gaussian_filter(out[..., ch], cfg["CSMOOTH"], mode="nearest")
    return out

def encode(img_u8, T, cfg=CFG):
    H, W, _ = img_u8.shape
    ycc = to_ycc(img_u8.astype(np.float64))
    leaf = plan_tree(ycc, cfg["TREE"] * T, cfg["MIN_LEVEL"])
    c = Coder()
    out = stream_codec(c, H, W, T, cfg, ycc, leaf)
    return struct.pack(">HHf", W, H, T) + c.finish(), out

def decode(stream, cfg=CFG):
    W, H, T = struct.unpack(">HHf", stream[:8])
    bits = np.unpackbits(np.frombuffer(stream[8:], np.uint8))
    return stream_codec(Coder(bits), H, W, T, cfg)

def rgb8(ycc):
    return np.clip(np.rint(to_rgb(ycc)), 0, 255).astype(np.uint8)

def ssim(a, b):
    return structural_similarity(a, b, channel_axis=-1, data_range=255)

# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    ims = test_images()
    for k in (0.0, 0.7):
        cfg = dict(CFG, GRAIN_K=k)
        s, d = encode(ims["astronaut"], 8, cfg)
        assert np.array_equal(decode(s, cfg), d), "decoder disagrees with encoder"
    print(f"round trip OK (with and without the texture layer)\n")

    print("=== PART 1: pattern stamps (texture layer off) — size vs others at the same PSNR ===")
    print(f"{'image':<10}{'T':>4}{'bytes':>8}{'dB':>6} | {'JPEG':>7}{'x':>6} | {'WebP':>7}{'x':>6} | {'AVIF':>7}{'x':>6}")
    curves = {}
    for name, img in ims.items():
        curves[name] = {f: ref_curve(img, f) for f in ("JPEG", "WEBP", "AVIF")}
        for T in (4, 8, 14):
            stream, out = encode(img, T)
            db = psnr(img, to_rgb(out))
            row = f"{name:<10}{T:>4}{len(stream):>8,}{db:>6.1f} |"
            for f in ("JPEG", "WEBP", "AVIF"):
                b = bytes_for(db, curves[name][f])
                row += f"{b:>7,}{len(stream) / b:>5.2f}x |" if b else f"{'never':>7}{'':>6} |"
            print(row.rstrip(" |"))
        print()
    print("x = BHG size / other format's size at the same quality (below 1.00x = BHG is smaller)\n")

    print("=== PART 2: texture layer (opacity per 16x16) — same file, judged two ways ===")
    print(f"{'image':<10}{'T':>4}{'layer':>6}{'bytes':>8}{'PSNR':>6}{'SSIM':>7} | JPEG same size: {'PSNR':>5}{'SSIM':>7}")
    for name, img in ims.items():
        for T in (8, 14):
            for k in (0.0, 0.7):
                stream, out = encode(img, T, dict(CFG, GRAIN_K=k))
                o8 = rgb8(out)
                jb = max((q for q in range(1, 101) if len(jpeg_bytes(img, q)) <= len(stream)), default=1)
                jd = np.array(Image.open(io.BytesIO(jpeg_bytes(img, jb))).convert("RGB"))
                print(f"{name:<10}{T:>4}{('on' if k else 'off'):>6}{len(stream):>8,}{psnr(img, o8):>6.1f}"
                      f"{ssim(img, o8):>7.3f} | {'':>15}{psnr(img, jd):>5.1f}{ssim(img, jd):>7.3f}")
        print()
    make_visual(ims["cat"])
    print(f"total time {time.time() - t0:.0f} s")

def jpeg_bytes(img, q):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=q)
    return buf.getvalue()

def make_visual(img, T=14, path="bhg_v4_fur.png"):
    """Side by side on the cat's fur, all at about the same file size."""
    s_plain, plain = encode(img, T)
    s_tex, tex = encode(img, T, dict(CFG, GRAIN_K=0.7))
    q = max((q for q in range(1, 101) if len(jpeg_bytes(img, q)) <= len(s_tex)), default=1)
    jpg = np.array(Image.open(io.BytesIO(jpeg_bytes(img, q))).convert("RGB"))
    y0, x0, c = 40, 140, 150                     # fur region
    panels = [("Original", img), (f"JPEG {len(jpeg_bytes(img, q)) / 1000:.1f} KB", jpg),
              (f"BHG {len(s_plain) / 1000:.1f} KB", rgb8(plain)),
              (f"BHG + fur layer {len(s_tex) / 1000:.1f} KB", rgb8(tex))]
    scale, pad, lab = 2, 8, 30
    W = 2 * c * scale + 3 * pad
    canvas = Image.new("RGB", (W, 2 * (c * scale + lab) + 3 * pad), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:
        font = ImageFont.load_default()
    for i, (title, im) in enumerate(panels):
        r, col = divmod(i, 2)
        x = pad + col * (c * scale + pad)
        y = pad + r * (c * scale + lab + pad)
        crop = Image.fromarray(im[y0:y0 + c, x0:x0 + c]).resize((c * scale, c * scale), Image.NEAREST)
        d.text((x, y + 4), title, fill=(20, 20, 20), font=font)
        canvas.paste(crop, (x, y + lab))
    canvas.save(path)
    print(f"saved {path}")

if __name__ == "__main__":
    main()
