#!/usr/bin/env python3
"""
bh_discovery_test.py - does "never off by more than X" hide new discoveries?

The standard astronomy check ("inject and recover"):
  1. Hide 200 fake faint objects in a real raw telescope frame (M13), from barely
     detectable (signal-to-noise 3) to clear (10).
  2. Compress the frame with the BH star coder under different promises.
  3. Run a normal object finder on the rebuilt frame and count how many fakes it finds,
     compared with the uncompressed frame.

Promises tested:
  same X everywhere (a fraction of the noise), and
  "tight near known stars, loose in empty sky" - the idea that risks losing new bodies.
Run: python3 bh_discovery_test.py
"""
import sys
import time

import numpy as np
from scipy import ndimage

sys.path.insert(0, "/home/claude")
from bhg_v3_photo import Coder, Model
from bh_star_test import load, noise_sigma, TILE

PSF_S = 1.5                     # star blur (pixels); fake objects use this shape
SNRS = (3, 4, 5, 7, 10)

def bh_tile_map(c, tile, Xm):
    """BH star coder with a different X allowed per pixel (Xm known to both sides)."""
    H, W = tile.shape
    rec = np.zeros((H, W), np.int64)
    size = [Model(24) for _ in range(8)]
    for y in range(H):
        for x in range(W):
            X = int(Xm[y, x])
            step = 2 * X + 1
            a = rec[y, x - 1] if x else (rec[y - 1, x] if y else 0)
            b = rec[y - 1, x] if y else a
            cc = rec[y - 1, x - 1] if x and y else b
            d = rec[y - 1, x + 1] if y and x + 1 < W else b
            pred = min(a, b) if cc >= max(a, b) else max(a, b) if cc <= min(a, b) else a + b - cc
            ctx = min(7, int((abs(a - cc) + abs(b - cc) + abs(d - b)) // step).bit_length())
            e = int(tile[y, x] - pred)
            q = (abs(e) + X) // step * (1 if e >= 0 else -1)
            z = 2 * q if q >= 0 else -2 * q - 1
            n = z.bit_length()
            c.symbol(size[ctx], n)
            if n > 1:
                c.uniform(1 << (n - 1), z - (1 << (n - 1)))
            rec[y, x] = pred + q * step
    return rec

def compress(img, Xmap, map_bits=0):
    total, rec = map_bits // 8, np.zeros_like(img)
    for ty in range(0, img.shape[0], TILE):
        for tx in range(0, img.shape[1], TILE):
            c = Coder()
            rec[ty:ty + TILE, tx:tx + TILE] = bh_tile_map(c, img[ty:ty + TILE, tx:tx + TILE],
                                                           Xmap[ty:ty + TILE, tx:tx + TILE])
            total += len(c.finish()) + 2
    return total, rec

def psf_kernel(r=5):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    k = np.exp(-(x ** 2 + y ** 2) / (2 * PSF_S ** 2))
    return k / k.sum()

def find_objects(img, thresh=4.5):
    """A normal object finder: remove the sky (an average, like standard astronomy tools), blur with
    the star shape, keep peaks above `thresh` times the blurred noise."""
    f = img.astype(np.float64)
    med = np.median(f)
    sig = 1.4826 * np.median(np.abs(f - med))
    sky = np.where(f > med + 5 * sig, med, f)               # hide bright stars, then AVERAGE the sky
    bg = ndimage.gaussian_filter(sky, 12)                   # (a median here jumps with rounding steps)
    m = ndimage.convolve(f - bg, psf_kernel())
    s = 1.4826 * np.median(np.abs(m - np.median(m)))
    pk = (m == ndimage.maximum_filter(m, 5)) & (m > thresh * s)
    return np.argwhere(pk)

def inject(img, sigma, rng, n_each=40):
    """Add fake faint objects of known signal-to-noise; returns new image and their positions/levels."""
    out = img.astype(np.float64).copy()
    k = psf_kernel()
    r = k.shape[0] // 2
    fakes = []
    for snr in SNRS:
        flux = snr * sigma * np.sqrt(4 * np.pi) * PSF_S        # matched-filter signal-to-noise
        for _ in range(n_each):
            y, x = rng.integers(20, img.shape[0] - 20, 2)
            out[y - r:y + r + 1, x - r:x + r + 1] += rng.poisson(np.maximum(flux * k, 0))
            fakes.append((y, x, snr))
    return np.rint(out).astype(np.int64), fakes

def recovered(found, fakes):
    hits = {s: 0 for s in SNRS}
    if len(found):
        for y, x, s in fakes:
            if np.min(np.hypot(found[:, 0] - y, found[:, 1] - x)) <= 2:
                hits[s] += 1
    return hits

def main():
    t0 = time.time()
    base = load()["m13 raw"]
    sigma = noise_sigma(base)
    known = find_objects(base, 5)                                # what the camera already knows about
    near = np.zeros(base.shape, bool)
    for y, x in known:
        near[max(0, y - 8):y + 9, max(0, x - 8):x + 9] = True
    near_blocks = ndimage.maximum_filter(near.astype(np.uint8), 16) > 0
    q = lambda f: max(1, int(round(sigma * f)))
    setups = [("uncompressed", None),
              ("same X everywhere, X = 1/4 noise", np.full(base.shape, q(0.25))),
              ("same X everywhere, X = 1/2 noise", np.full(base.shape, q(0.5))),
              ("same X everywhere, X = 1 x noise", np.full(base.shape, q(1.0))),
              ("tight near known stars (1/4), loose sky (2x)", np.where(near_blocks, q(0.25), q(2.0)))]
    print(f"Raw M13 frame (512 x 512), noise {sigma:.0f}. 400 fake faint objects hidden (2 rounds x 200).")
    print(f"The finder already knew {len(known)} real objects before the fakes were added.\n")
    header = "".join(f"{'S/N ' + str(s):>8}" for s in SNRS)
    print(f"  {'promise':<46}{'bits/px':>8}{header}{'false finds':>13}")
    for label, Xm in setups:
        tot_hits, tot_false, bits = {s: 0 for s in SNRS}, 0, 0.0
        for seed in (1, 2):
            rng = np.random.default_rng(seed)
            img, fakes = inject(base, sigma, rng)
            if Xm is None:
                rec, b = img, img.size * 2
            else:
                b, rec = compress(img, Xm, map_bits=(img.size // 256) if "loose" in label else 0)
                assert np.abs(rec - img).max() <= Xm.max()
            found = find_objects(rec)
            h = recovered(found, fakes)
            for s in SNRS:
                tot_hits[s] += h[s]
            truth = np.array([(y, x) for y, x, _ in fakes] + [tuple(k) for k in known])
            tot_false += sum(np.min(np.hypot(truth[:, 0] - y, truth[:, 1] - x)) > 2 for y, x in found)
            bits += b * 8 / img.size / 2
        row = "".join(f"{tot_hits[s] / 80 * 100:>7.0f}%" for s in SNRS)
        bp = "-" if Xm is None else f"{bits:.2f}"
        print(f"  {label:<46}{bp:>8}{row}{tot_false / 2:>13.1f}", flush=True)
    print("\n  % = share of the hidden faint objects the finder still found (S/N 3 = barely there, 10 = clear).")
    print(f"  The loose-sky version also sends a 1-bit-per-16x16-block map of where the tight zones are.")
    print(f"  ({time.time() - t0:.0f} s)")

if __name__ == "__main__":
    main()
