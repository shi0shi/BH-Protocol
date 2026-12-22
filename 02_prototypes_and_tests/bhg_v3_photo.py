#!/usr/bin/env python3
"""
bhg_v3_photo.py - making BHG photos smaller.

Builds on the v2 quadtree (implicit Z-order scan, no coordinates) and adds:
  1. SLOPES      big leaves store a brightness gradient (x and y slope), so one
                 big leaf can cover a smooth fade instead of hundreds of squares
  2. LUMA/CHROMA brightness (Y) and color (Co, Cg) are split, like the spec's
                 color-vs-luma idea; color is stored coarser (eyes care less)
  3. PREDICTION  each leaf's value is guessed from the pixels just above and
                 to the left (already drawn), and only the surprise is sent
  4. ARITHMETIC  an adaptive "Morse code" coder: values that show up often get
     CODER       fewer bits, and it keeps learning as it goes

The decoder rebuilds the image from the bytes alone; the script checks that
the decoder's picture equals the encoder's picture exactly.

Compared against JPEG (1992), WebP (2010) and AVIF (2019) at the same
quality (PSNR). Tested on 3 photos so it isn't tuned to just one.

Run: python3 bhg_v3_photo.py      (needs numpy pillow scikit-image)
"""
import io
import struct
import time

import numpy as np
from PIL import Image

TOP = 5                                     # 32x32 top blocks
ZORDER = ((0, 0), (0, 1), (1, 0), (1, 1))

# ---------------------------------------------------------------------------
# Color transform: RGB <-> Y (brightness), Co, Cg (color)
# ---------------------------------------------------------------------------
def to_ycc(rgb):
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.stack([R / 4 + G / 2 + B / 4, R / 2 - B / 2, -R / 4 + G / 2 - B / 4], -1)

def to_rgb(ycc):
    Y, Co, Cg = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    return np.stack([Y + Co - Cg, Y + Cg, Y - Co - Cg], -1)

# ---------------------------------------------------------------------------
# Adaptive arithmetic coder (Witten-Neal-Cleary style, 32-bit)
# ---------------------------------------------------------------------------
HALF, QUARTER, TOPV = 1 << 31, 1 << 30, (1 << 32) - 1

class Model:
    """Learns how often each symbol appears; frequent symbols get fewer bits."""
    def __init__(self, n):
        self.f = np.ones(n, np.int64)

    def cum(self):
        return np.concatenate(([0], np.cumsum(self.f)))

    def update(self, s):
        self.f[s] += 24
        if self.f.sum() > (1 << 16):
            self.f = (self.f + 1) // 2

class Coder:
    """One object does both jobs: encode (bits=None) or decode (bits given)."""
    def __init__(self, bits=None):
        self.low, self.high, self.pending = 0, TOPV, 0
        self.decoding = bits is not None
        self.out, self.bits, self.pos, self.code = [], bits, 0, 0
        if self.decoding:
            for _ in range(32):
                self.code = (self.code << 1) | self._bit()

    def _bit(self):
        b = self.bits[self.pos] if self.pos < len(self.bits) else 0
        self.pos += 1
        return int(b)

    def _emit(self, b):
        self.out.append(b)
        self.out.extend([1 - b] * self.pending)
        self.pending = 0

    def _narrow(self, lo, hi, total):
        rng = self.high - self.low + 1
        self.high = self.low + rng * hi // total - 1
        self.low = self.low + rng * lo // total
        while True:
            if self.high < HALF:
                if not self.decoding:
                    self._emit(0)
            elif self.low >= HALF:
                if not self.decoding:
                    self._emit(1)
                self.low -= HALF; self.high -= HALF; self.code -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                if not self.decoding:
                    self.pending += 1
                self.low -= QUARTER; self.high -= QUARTER; self.code -= QUARTER
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1
            if self.decoding:
                self.code = (self.code << 1) | self._bit()

    def symbol(self, model, s=None):
        c = model.cum()
        total = int(c[-1])
        if self.decoding:
            rng = self.high - self.low + 1
            v = ((self.code - self.low + 1) * total - 1) // rng
            s = int(np.searchsorted(c, v, side="right") - 1)
        self._narrow(int(c[s]), int(c[s + 1]), total)
        model.update(s)
        return s

    def uniform(self, n, v=None):
        if self.decoding:
            rng = self.high - self.low + 1
            v = ((self.code - self.low + 1) * n - 1) // rng
        self._narrow(v, v + 1, n)
        return v

    def integer(self, model, v=None):
        """Signed integer: small values through the learning model, big ones escape."""
        z = None if v is None else (2 * v if v >= 0 else -2 * v - 1)
        esc = len(model.f) - 1
        s = self.symbol(model, None if z is None else min(z, esc))
        if s == esc:
            z = esc + self.uniform(4096, None if z is None else z - esc)
        else:
            z = s
        return z // 2 if z % 2 == 0 else -(z + 1) // 2

    def finish(self):
        self.pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        return np.packbits(np.array(self.out, np.uint8)).tobytes()

# ---------------------------------------------------------------------------
# Tree planning: where to split (encoder only)
# ---------------------------------------------------------------------------
def plan_tree(ycc, T, slopes):
    H, W, _ = ycc.shape
    active = np.ones((H >> TOP, W >> TOP), bool)
    leaf = {}
    for level in range(TOP, -1, -1):
        s = 1 << level
        v = ycc.reshape(H // s, s, W // s, s, 3)
        mean = v.mean(axis=(1, 3))
        rec = np.broadcast_to(mean[:, None, :, None, :], v.shape).copy()
        if slopes and s >= 4:
            u = np.arange(s) - (s - 1) / 2
            den = s * (u ** 2).sum()
            Yb = v[..., 0]
            gx = (Yb * u[None, None, None, :]).sum(axis=(1, 3)) / den
            gy = (Yb * u[None, :, None, None]).sum(axis=(1, 3)) / den
            rec[..., 0] += gx[:, None, :, None] * u[None, None, None, :] + gy[:, None, :, None] * u[None, :, None, None]
        e = to_rgb(v - rec)
        rms = np.sqrt((e ** 2).mean(axis=(1, 3, 4)))
        lf = active & ((rms <= T) | (level == 0))
        leaf[level] = lf
        active = np.repeat(np.repeat(active & ~lf, 2, 0), 2, 1)
    return leaf

# ---------------------------------------------------------------------------
# The codec: ONE traversal used for both encoding and decoding
# ---------------------------------------------------------------------------
QY, QC, QG = 1.0, 1.0, 1.0                  # quantizer step = ratio x T (tuned on astronaut + coffee; cat is held out)

def run_codec(coder, H, W, T, slopes, ycc=None, leaf=None):
    qY, qC, qG = max(1.0, QY * T), max(2.0, QC * T), max(1.0, QG * T)
    dec = np.zeros((H, W, 3))
    leaves = []
    m_split = {l: Model(2) for l in range(1, TOP + 1)}
    m_Y = {l: Model(64) for l in range(TOP + 1)}
    m_C = {l: Model(64) for l in range(TOP + 1)}
    m_G = {l: Model(64) for l in range(2, TOP + 1)}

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
        if level > 0:
            split = coder.symbol(m_split[level], None if leaf is None else int(not leaf[level][y >> level, x >> level]))
        if split:
            h = s // 2
            for dy, dx in ZORDER:
                rec(level - 1, y + dy * h, x + dx * h)
            return
        p = predict(y, x, s)
        enc = ycc is not None
        if enc:
            blk = ycc[y:y + s, x:x + s]
            mean = blk.reshape(-1, 3).mean(axis=0)
        rY = coder.integer(m_Y[level], int(np.rint((mean[0] - p[0]) / qY)) if enc else None)
        rCo = coder.integer(m_C[level], int(np.rint((mean[1] - p[1]) / qC)) if enc else None)
        rCg = coder.integer(m_C[level], int(np.rint((mean[2] - p[2]) / qC)) if enc else None)
        kx = ky = 0
        if slopes and s >= 4:
            u = np.arange(s) - (s - 1) / 2
            if enc:
                den = s * (u ** 2).sum()
                gx = (blk[..., 0] * u[None, :]).sum() / den
                gy = (blk[..., 0] * u[:, None]).sum() / den
                kx, ky = int(np.rint(gx * s / qG)), int(np.rint(gy * s / qG))
            kx = coder.integer(m_G[level], kx if enc else None)
            ky = coder.integer(m_G[level], ky if enc else None)
        Yh = p[0] + rY * qY
        out = np.empty((s, s, 3))
        out[..., 0] = Yh
        if kx or ky:
            u = np.arange(s) - (s - 1) / 2
            out[..., 0] += (kx * qG / s) * u[None, :] + (ky * qG / s) * u[:, None]
        out[..., 1] = p[1] + rCo * qC
        out[..., 2] = p[2] + rCg * qC
        dec[y:y + s, x:x + s] = out
        leaves.append((level, y, x))

    for by in range(H >> TOP):
        for bx in range(W >> TOP):
            rec(TOP, by << TOP, bx << TOP)
    return dec, leaves

SMOOTH_K = 0.1                              # 0 = off (hard block edges); tuned on astronaut + coffee

def smooth(dec, leaves, H, W):
    """Decoder-side feathering: each leaf blends softly into its neighbors
    (the Gaussian-splat idea). Costs zero bytes."""
    if not SMOOTH_K:
        return dec
    from scipy.ndimage import gaussian_filter
    num, den = np.zeros((H, W, 3)), np.zeros((H, W))
    by_level = {}
    for l, y, x in leaves:
        by_level.setdefault(l, []).append((y, x))
    for l, pos in by_level.items():
        s = 1 << l
        m = np.zeros((H, W))
        for y, x in pos:
            m[y:y + s, x:x + s] = 1
        sig = SMOOTH_K * s
        den += gaussian_filter(m, sig, mode="nearest")
        for ch in range(3):
            num[..., ch] += gaussian_filter(dec[..., ch] * m, sig, mode="nearest")
    return num / np.maximum(den, 1e-9)[..., None]

def encode(img_u8, T, slopes=True):
    H, W, _ = img_u8.shape
    ycc = to_ycc(img_u8.astype(np.float64))
    leaf = plan_tree(ycc, T, slopes)
    c = Coder()
    dec, leaves = run_codec(c, H, W, T, slopes, ycc, leaf)
    header = struct.pack(">HHfB", W, H, T, int(slopes))
    return header + c.finish(), smooth(dec, leaves, H, W)

def decode(stream):
    W, H, T, slopes = struct.unpack(">HHfB", stream[:9])
    bits = np.unpackbits(np.frombuffer(stream[9:], np.uint8))
    dec, leaves = run_codec(Coder(bits), H, W, T, bool(slopes))
    return smooth(dec, leaves, H, W)

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - np.clip(np.rint(b), 0, 255)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)

def ref_curve(img, fmt):
    pts = []
    qs = range(1, 101) if fmt != "AVIF" else range(1, 101, 3)
    for q in qs:
        for opt in ([{"subsampling": 0}, {"subsampling": 2}] if fmt == "JPEG" else [{}]):
            buf = io.BytesIO()
            kw = dict(quality=q, **opt)
            if fmt == "WEBP":
                kw["method"] = 6
            Image.fromarray(img).save(buf, fmt, **kw)
            dec = np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
            pts.append((len(buf.getvalue()), psnr(img, dec)))
    return pts

def bytes_for(db, curve):
    ok = [b for b, p in curve if p >= db]
    return min(ok) if ok else None

def test_images():
    from skimage import data
    ims = {"astronaut": data.astronaut(), "coffee": data.coffee(), "cat": data.chelsea()}
    return {k: np.ascontiguousarray(v[: v.shape[0] // 32 * 32, : v.shape[1] // 32 * 32])
            for k, v in ims.items()}

def main():
    t0 = time.time()
    img = test_images()["astronaut"]
    s, d = encode(img, 8)
    assert np.array_equal(decode(s), d), "decoder disagrees with encoder"
    print(f"round trip OK: decoder rebuilds the encoder's picture exactly ({time.time() - t0:.1f} s)\n")

    print(f"{'image':<10}{'T':>4}{'slopes':>7}{'bytes':>8}{'dB':>6} | "
          f"{'JPEG':>7}{'x':>6} | {'WebP':>7}{'x':>6} | {'AVIF':>7}{'x':>6}")
    for name, img in test_images().items():
        curves = {f: ref_curve(img, f) for f in ("JPEG", "WEBP", "AVIF")}
        for T in (5, 9, 15):
            for slopes in (False, True):
                stream, decimg = encode(img, T, slopes)
                db = psnr(img, to_rgb(decimg))
                row = f"{name:<10}{T:>4}{('yes' if slopes else 'no'):>7}{len(stream):>8,}{db:>6.1f} |"
                for f in ("JPEG", "WEBP", "AVIF"):
                    b = bytes_for(db, curves[f])
                    row += f"{b:>7,}{len(stream) / b:>5.2f}x |" if b else f"{'never':>7}{'':>6} |"
                print(row.rstrip(" |"))
        print()
    print("x = BHG size / other format's size at the same quality (below 1.00x = BHG is smaller)")
    print(f"total time {time.time() - t0:.0f} s")

if __name__ == "__main__":
    main()
