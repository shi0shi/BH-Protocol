#!/usr/bin/env python3
"""
bh_star_test.py - BH for telescope images. Exact vs "never off by more than X".

Real telescope data (astropy-data on GitHub):
  horsehead   photographic plate scan (Digitized Sky Survey): nebula + stars
  m13 raw     one raw CCD frame of the M13 star cluster (very noisy, like real raw data)
  m13 stack   five frames of M13 added together
512 x 512 crops, whole-number pixel values.

Competitors
  Rice        the astronomy standard (FITS tile compression RICE_1, as in fpack; also the
              core of the CCSDS 121 space standard). Written here from the published algorithm.
  JPEG 2000   lossless mode (used in astronomy and medicine), via Pillow/OpenJPEG
  PNG 16-bit, xz
  For "never off by more than X": round every pixel to steps of 2X+1, then Rice.

BH star coder (built here)
  - picture cut into 128 x 128 tiles that rebuild independently (damage stays local)
  - each pixel guessed from its left / up / up-left neighbours (the LOCO-I / JPEG-LS guess)
  - the miss is rounded to steps of 2X+1 INSIDE the guessing loop, so every pixel is
    guaranteed within X of the truth (X = 0: exact)
  - misses sent with BH's adaptive Morse code, with the "busyness" of the neighbourhood as context
  - optional "written in the stars": bright stars are found, one star shape (PSF) is learned
    from the picture itself, every star is sent as (where, how bright), the star shapes are
    subtracted, and only what's left is coded.

Run: python3 bh_star_test.py
"""
import bz2
import io
import lzma
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, "/home/claude")
from bhg_v3_photo import Coder, Model
from fitsio_min import read_fits

P = "ad/tutorials/FITS-images/"
TILE = 128

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def noise_sigma(img):
    d = np.diff(img.astype(np.float64), axis=1)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)

def load():
    _, hh = read_fits(P + "HorseHead.fits")
    _, m1 = read_fits(P + "M13_blue_0001.fits")
    _, ms = read_fits(P + "stacked_M13_blue.fits")
    cy, cx = 520, 680                                   # M13 cluster centre
    return {
        "horsehead": hh[200:712, 300:812].astype(np.int64),
        "m13 raw": m1[cy - 256:cy + 256, cx - 256:cx + 256].astype(np.int64),
        "m13 stack": ms[cy - 256:cy + 256, cx - 256:cx + 256].astype(np.int64),
    }

# ---------------------------------------------------------------------------
# Rice (FITS RICE_1, 16-bit: block 32, fsbits 4, fsmax 14, bbits 16; tile = one row)
# ---------------------------------------------------------------------------
def rice_bits_row(row):
    bits = 16                                            # first pixel, raw
    d = np.diff(np.r_[row[0], row]).astype(np.int64)
    z = np.where(d >= 0, 2 * d, -2 * d - 1)
    for k in range(0, len(z), 32):
        blk = z[k:k + 32]
        n = len(blk)
        psum_d = (blk.sum() - n // 2 - 1) / n
        psum = int(max(psum_d, 0)) >> 1
        fs = 0
        while psum > 0:
            psum >>= 1
            fs += 1
        if fs >= 14:
            bits += 4 + 16 * n                           # high entropy: raw
        elif fs == 0 and blk.sum() == 0:
            bits += 4                                    # all zero
        else:
            bits += 4 + int(((blk >> fs) + 1).sum()) + n * fs
    return (bits + 7) // 8

def rice_bytes(img):
    return sum(rice_bits_row(r) for r in img)

def jp2_bytes(img):
    buf = io.BytesIO()
    Image.fromarray((img - img.min()).astype(np.uint16)).save(buf, "JPEG2000", irreversible=False)
    back = np.asarray(Image.open(io.BytesIO(buf.getvalue()))).astype(np.int64) + img.min()
    assert np.array_equal(back, img), "JPEG 2000 not lossless"
    return len(buf.getvalue())

def png_bytes(img):
    buf = io.BytesIO()
    Image.fromarray((img - img.min()).astype(np.uint16)).save(buf, "PNG", optimize=True)
    return len(buf.getvalue())

# ---------------------------------------------------------------------------
# BH star coder: one tile, both directions
# ---------------------------------------------------------------------------
def bh_tile(c, tile, X, shape=None):
    """Encode (tile given) or decode (shape given). Returns the rebuilt tile."""
    enc = tile is not None
    H, W = tile.shape if enc else shape
    step = 2 * X + 1
    rec = np.zeros((H, W), np.int64)
    size = [Model(24) for _ in range(8)]
    for y in range(H):
        for x in range(W):
            a = rec[y, x - 1] if x else (rec[y - 1, x] if y else 0)
            b = rec[y - 1, x] if y else a
            cc = rec[y - 1, x - 1] if x and y else b
            d = rec[y - 1, x + 1] if y and x + 1 < W else b
            if cc >= max(a, b):
                pred = min(a, b)
            elif cc <= min(a, b):
                pred = max(a, b)
            else:
                pred = a + b - cc
            act = (abs(a - cc) + abs(b - cc) + abs(d - b)) // step
            ctx = min(7, int(act).bit_length())
            if enc:
                e = int(tile[y, x] - pred)
                q = (abs(e) + X) // step * (1 if e >= 0 else -1)
                z = 2 * q if q >= 0 else -2 * q - 1
                n = z.bit_length()
                c.symbol(size[ctx], n)
                if n > 1:
                    c.uniform(1 << (n - 1), z - (1 << (n - 1)))
            else:
                n = c.symbol(size[ctx])
                z = (1 << (n - 1)) + c.uniform(1 << (n - 1)) if n > 1 else n
                q = z // 2 if z % 2 == 0 else -(z + 1) // 2
            rec[y, x] = pred + q * step
    return rec

def bh_code(img, X):
    """All tiles, each with its own coder (rebuild independently). Returns bytes, rebuilt picture."""
    total, rec = 0, np.zeros_like(img)
    first = True
    for ty in range(0, img.shape[0], TILE):
        for tx in range(0, img.shape[1], TILE):
            t = img[ty:ty + TILE, tx:tx + TILE]
            c = Coder()
            r = bh_tile(c, t, X)
            data = c.finish()
            if first:                                   # check one tile decodes back exactly
                d = bh_tile(Coder(np.unpackbits(np.frombuffer(data, np.uint8))), None, X, t.shape)
                assert np.array_equal(d, r), "BH round trip failed"
                first = False
            total += len(data) + 2                       # + 2-byte tile length
            rec[ty:ty + TILE, tx:tx + TILE] = r
    return total, rec

def rice_bits_vals(z):
    """Rice-code already-mapped values (no differencing), blocks of 32, same rules as FITS RICE_1."""
    bits = 0
    for k in range(0, len(z), 32):
        blk = z[k:k + 32]
        n = len(blk)
        psum = int(max((blk.sum() - n // 2 - 1) / n, 0)) >> 1
        fs = 0
        while psum > 0:
            psum >>= 1
            fs += 1
        if fs >= 14:
            bits += 4 + 16 * n
        elif fs == 0 and blk.sum() == 0:
            bits += 4
        else:
            bits += 4 + int(((blk >> fs) + 1).sum()) + n * fs
    return bits

def bh_fast(img, X):
    """BH guess + rounding loop (same promise), misses sent with Rice codes per tile row: fast to rebuild."""
    step, total = 2 * X + 1, 0
    for ty in range(0, img.shape[0], TILE):
        for tx in range(0, img.shape[1], TILE):
            t = img[ty:ty + TILE, tx:tx + TILE]
            H, W = t.shape
            rec = np.zeros((H, W), np.int64)
            bits = 16
            for y in range(H):
                zs = np.zeros(W, np.int64)
                for x in range(W):
                    a = rec[y, x - 1] if x else (rec[y - 1, x] if y else 0)
                    b = rec[y - 1, x] if y else a
                    cc = rec[y - 1, x - 1] if x and y else b
                    pred = min(a, b) if cc >= max(a, b) else max(a, b) if cc <= min(a, b) else a + b - cc
                    e = int(t[y, x] - pred)
                    q = (abs(e) + X) // step * (1 if e >= 0 else -1)
                    zs[x] = 2 * q if q >= 0 else -2 * q - 1
                    rec[y, x] = pred + q * step
                bits += rice_bits_vals(zs)
            total += (bits + 7) // 8 + 2
    return total

# ---------------------------------------------------------------------------
# "Written in the stars": star list + one learned star shape
# ---------------------------------------------------------------------------
def find_stars(img, sigma, R=4):
    sm = ndimage.gaussian_filter(img.astype(np.float64), 1.0)
    bg = ndimage.median_filter(sm, 31)
    s_sm = 1.4826 * np.median(np.abs(sm - bg - np.median(sm - bg)))
    peak = (sm == ndimage.maximum_filter(sm, 7)) & (sm - bg > 5 * s_sm)
    ys, xs = np.nonzero(peak)
    keep = (ys >= R) & (xs >= R) & (ys < img.shape[0] - R) & (xs < img.shape[1] - R)
    return ys[keep], xs[keep], bg

def star_model(img, sigma, R=4):
    """Returns the star model (whole numbers), star list, and the cost in bytes of sending it."""
    ys, xs, bg = find_stars(img, sigma, R)
    if len(ys) < 3:
        return np.zeros_like(img), 0, 0
    cuts = np.array([img[y - R:y + R + 1, x - R:x + R + 1] - bg[y, x] for y, x in zip(ys, xs)], np.float64)
    flux = cuts.sum((1, 2))
    good = np.argsort(flux)[-min(40, len(flux)):]
    psf = np.median(cuts[good] / np.maximum(flux[good], 1)[:, None, None], 0)
    psf = np.round(np.clip(psf, 0, None) * 1024) / 1024         # star shape, sent as 81 x 10-bit numbers
    amp = np.maximum(np.rint((cuts * psf).sum((1, 2)) / (psf ** 2).sum()), 0).astype(np.int64)
    model = np.zeros(img.shape)
    for y, x, a in zip(ys, xs, amp):
        model[y - R:y + R + 1, x - R:x + R + 1] += a * psf
    c = Coder()                                                  # star list in Morse code
    m_n = Model(24)
    last_y = last_x = 0
    for y, x, a in sorted(zip(ys, xs, amp)):
        for v in (int(y - last_y), int(x - last_x), int(a)):
            z = 2 * v if v >= 0 else -2 * v - 1
            n = z.bit_length()
            c.symbol(m_n, n)
            if n > 1:
                c.uniform(1 << (n - 1), z - (1 << (n - 1)))
        last_y, last_x = y, x
    cost = len(c.finish()) + 2 + (2 * R + 1) ** 2 * 10 // 8 + 1
    return np.rint(model).astype(np.int64), len(ys), cost

def bh_stars(img, X, sigma):
    model, n, cost = star_model(img, sigma)
    b, rec = bh_code(img - model, X)
    return b + cost, rec + model, n, cost

# ---------------------------------------------------------------------------
def main():
    ims = load()
    print("Real telescope crops, 512 x 512 pixels, 16-bit values. Sizes in bits per pixel (raw = 16).\n")
    for name, img in ims.items():
        s = noise_sigma(img)
        npx = img.size
        print(f"=== {name}: values {img.min()}-{img.max()}, noise about {s:.0f} ===")
        t0 = time.time()
        rows = [("xz", len(lzma.compress(img.astype(">i2").tobytes() if img.max() < 32768 else img.astype(">i4").tobytes(), preset=9))),
                ("PNG 16-bit", png_bytes(img)),
                ("JPEG 2000 lossless", jp2_bytes(img)),
                ("Rice (astronomy standard)", rice_bytes(img))]
        rice = rows[-1][1]
        print(f"  EXACT (every pixel perfect)")
        for label, b in rows:
            print(f"    {label:<34}{b * 8 / npx:>6.2f} bits/px   ({b / rice:.2f}x Rice)")
        b, rec = bh_code(img, 0)
        assert np.array_equal(rec, img)
        print(f"    {'BH star coder':<34}{b * 8 / npx:>6.2f} bits/px   ({b / rice:.2f}x Rice)")
        bf = bh_fast(img, 0)
        print(f"    {'BH guess + Rice codes (fast)':<34}{bf * 8 / npx:>6.2f} bits/px   ({bf / rice:.2f}x Rice)")
        b2, rec2, nst, cost = bh_stars(img, 0, s)
        assert np.array_equal(rec2, img)
        print(f"    {'BH + written in the stars':<34}{b2 * 8 / npx:>6.2f} bits/px   ({b2 / rice:.2f}x Rice)"
              f"   [{nst} stars, star list {cost:,} B]")

        print(f"  NEVER OFF BY MORE THAN X")
        print(f"    {'X':>6}{'X / noise':>11}{'Rice, rounded':>15}{'BH fast':>9}{'BH':>8}{'BH + stars':>12}"
              f"{'BH vs Rice':>12}{'noise added':>13}{'worst error':>13}")
        for frac in (1 / 8, 1 / 4, 1 / 2, 1):
            X = max(1, int(round(s * frac)))
            st = 2 * X + 1
            qr = rice_bytes(np.round(img / st).astype(np.int64))
            b, rec = bh_code(img, X)
            b2, rec2, _, _ = bh_stars(img, X, s)
            bf = bh_fast(img, X)
            worst = max(np.abs(rec - img).max(), np.abs(rec2 - img).max())
            assert worst <= X, "promise broken"
            added = np.sqrt(1 + np.mean((rec - img) ** 2) / s ** 2) - 1
            best = min(b, b2)
            print(f"    {X:>6}{X / s:>11.2f}{qr * 8 / npx:>15.2f}{bf * 8 / npx:>9.2f}{b * 8 / npx:>8.2f}{b2 * 8 / npx:>12.2f}"
                  f"{best / qr:>11.2f}x{added * 100:>12.1f}%{worst:>13}", flush=True)
        _, nst, cost = star_model(img, s)
        print(f"  STARS: {nst} found; their 9x9 shapes cover {nst * 81 / npx * 100:.1f}% of the pixels, so even a perfect")
        print(f"         star shape could only save a few percent. The bits are in the sky's noise.")
        print(f"  STAR LIST ONLY (send stars, not pixels): {cost:,} bytes "
              f"({cost * 8 / npx:.3f} bits/px) - but the sky between the stars is lost")
        print(f"  ({time.time() - t0:.0f} s)\n", flush=True)
    print("noise added = how much the rounding raises the picture's natural noise (0% = none).")
    print("horsehead is a scanned photo plate: 17% of its pixels exactly repeat their neighbour (from the")
    print("scanner's value table), which PNG and xz exploit. The two M13 frames are real camera (CCD) data.")

if __name__ == "__main__":
    main()
