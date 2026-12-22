#!/usr/bin/env python3
"""
bh_hologram_test.py - "shattered hologram": every packet carries a blurry copy of the WHOLE picture.

A picture is sent as 4 packets, two ways, coded with BHI (v5) and matched to about the same total size:
  tiles      packet k = one quarter of the picture (the normal way). A lost packet = a hole.
  hologram   packet k = every other pixel in both directions, starting at offset k (polyphase
             "multiple description coding"). Any packet alone = the whole picture, blurry;
             each extra packet makes it sharper. Missing pixels are filled from their neighbours.
Quality (PSNR) is averaged over every possible set of packets that arrive.
Run: python3 bh_hologram_test.py
"""
import itertools

import numpy as np
from PIL import Image
from scipy import ndimage

import bhg_v7_photo as V
from bhg_v3_photo import to_rgb

CFG = dict(V.CFG, WEDGE=False)

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - np.clip(np.rint(b), 0, 255)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)

def code(img, T):
    s, d = V.encode(np.ascontiguousarray(img), T, CFG)
    return len(s), np.clip(np.rint(to_rgb(d)), 0, 255)

PHASES = [(0, 0), (1, 1), (0, 1), (1, 0)]

def tiles(img, T):
    H, W, _ = img.shape
    parts = [(y, x) for y in (0, H // 2) for x in (0, W // 2)]
    out = [code(img[y:y + H // 2, x:x + W // 2], T) for y, x in parts]
    return sum(b for b, _ in out), [d for _, d in out], parts

def tiles_view(dec, parts, got, shape):
    H, W, _ = shape
    img = np.zeros(shape)
    have = np.zeros(shape[:2], bool)
    for k in got:
        y, x = parts[k]
        img[y:y + H // 2, x:x + W // 2] = dec[k]
        have[y:y + H // 2, x:x + W // 2] = True
    img[~have] = img[have].mean(0)                     # a hole: nothing known there
    return img

def holo(img, T):
    out = [code(img[py::2, px::2], T) for py, px in PHASES]
    return sum(b for b, _ in out), [d for _, d in out]

def holo_view(dec, got, shape):
    H, W, _ = shape
    img = np.zeros(shape)
    have = np.zeros((H, W))
    for k in got:
        py, px = PHASES[k]
        img[py::2, px::2] = dec[k]
        have[py::2, px::2] = 1
    k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float)
    num = np.stack([ndimage.convolve(img[..., c] * have, k, mode="nearest") for c in range(3)], -1)
    den = ndimage.convolve(have, k, mode="nearest")[..., None]
    filled = num / np.maximum(den, 1e-9)
    while (den[..., 0] == 0).any():                     # far from any received pixel: spread further
        num = np.stack([ndimage.uniform_filter(filled[..., c] * (den[..., 0] > 0), 5) for c in range(3)], -1)
        d2 = ndimage.uniform_filter((den[..., 0] > 0).astype(float), 5)[..., None]
        filled = np.where(den > 0, filled, num / np.maximum(d2, 1e-9))
        den = np.maximum(den, d2)
    return np.where(have[..., None] > 0, img, filled)

def main():
    ims = V.images()
    pics = {n: np.ascontiguousarray(ims[n][: ims[n].shape[0] // 64 * 64, : ims[n].shape[1] // 64 * 64])
            for n in ("astronaut", "coffee", "cat", "hubble")}
    print("Each picture = 4 packets. Quality (dB) when only some packets arrive, averaged over every combination.\n")
    print(f"{'picture':<10}{'way':<10}{'bytes':>8} |{'4 arrive':>10}{'3 arrive':>10}{'2 arrive':>10}{'1 arrives':>11}")
    summary = {"tiles": [], "hologram": []}
    shots = []
    for name, img in pics.items():
        tb, tdec, parts = tiles(img, 8)
        hb, hdec, hT = None, None, None
        for T in (8, 10, 12, 14, 17, 20):                   # match the hologram's size to the tiles'
            b, d = holo(img, T)
            if hb is None or abs(b - tb) < abs(hb - tb):
                hb, hdec, hT = b, d, T
        rows = {}
        for way, view, nbytes in (("tiles", lambda g: tiles_view(tdec, parts, g, img.shape), tb),
                                  ("hologram", lambda g: holo_view(hdec, g, img.shape), hb)):
            q = []
            for n in (4, 3, 2, 1):
                q.append(np.mean([psnr(img, view(g)) for g in itertools.combinations(range(4), n)]))
            rows[way] = q
            summary[way].append(q)
            print(f"{name:<10}{way:<10}{nbytes:>8,} |" + "".join(f"{v:>9.1f} " for v in q[:3]) + f"{q[3]:>10.1f}",
                  flush=True)
        if name == "astronaut":
            shots = [tiles_view(tdec, parts, (0,), img.shape), holo_view(hdec, (0,), img.shape),
                     holo_view(hdec, (0, 1), img.shape), holo_view(hdec, (0, 1, 2, 3), img.shape)]
    print(f"\n{'average':<10}{'tiles':<10}{'':>8} |" + "".join(f"{v:>9.1f} " for v in np.mean(summary['tiles'], 0)))
    print(f"{'':<10}{'hologram':<10}{'':>8} |" + "".join(f"{v:>9.1f} " for v in np.mean(summary['hologram'], 0)))
    gap = 8
    W = sum(s.shape[1] for s in shots) + gap * 3
    canvas = np.full((shots[0].shape[0], W, 3), 255, np.uint8)
    x = 0
    for s in shots:
        canvas[:, x:x + s.shape[1]] = np.clip(np.rint(s), 0, 255)
        x += s.shape[1] + gap
    Image.fromarray(canvas).resize((W // 2, shots[0].shape[0] // 2)).save("bh_hologram_view.png")
    print("\nbh_hologram_view.png: 1 packet as tiles | 1 packet as hologram | 2 hologram packets | all 4")

if __name__ == "__main__":
    main()
