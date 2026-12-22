"""bh_promise_image_test.py - Shio's promise rule for images (Oct 21, 2026).
Instead of keeping a FIXED 4 of 64 numbers per 8x8 block, each block keeps as many as it needs until EVERY
pixel in it is within X of the real value ("never off by more than X"). Smooth blocks need few numbers;
blocks with sharp edges between two shades get more. X is in brightness steps out of 255.
"""
import math
import numpy as np
from scipy.fft import dctn, idctn
from skimage import data, color
from skimage.metrics import peak_signal_noise_ratio as psnr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    import bh_corset_image_test as v1
B = 8

def promise(img, X):
    out = np.zeros_like(img); bits = 0; ks = []
    for y in range(0, img.shape[0], B):
        for x in range(0, img.shape[1], B):
            blk = img[y:y + B, x:x + B]; c = dctn(blk, norm="ortho").flatten()
            order = np.argsort(-np.abs(c)); order = np.r_[0, order[order != 0]]
            for k in range(0, 64):
                keep = np.zeros(64); keep[order[:k + 1]] = np.round(c[order[:k + 1]] * 255) / 255
                r = idctn(keep.reshape(B, B), norm="ortho")
                if np.abs(r - blk).max() <= X / 255 or k == 63:
                    break
            out[y:y + B, x:x + B] = r; ks.append(k)
            bits += 8 + 6 + k * 8 + math.log2(math.comb(63, k))     # DC + "how many" + kept numbers + positions
    return np.clip(out, 0, 1), bits / img.size, np.array(ks)

im = v1.blocks(color.rgb2gray(data.chelsea()).astype(float))
fixed = v1.code(im, 4, "smooth")
lines = [f"Cat. Fixed 4-of-64: {v1.bits(im, 4, 'smooth'):.2f} bits/px, worst pixel off by "
         f"{255 * np.abs(fixed - im).max():.0f}/255, PSNR {psnr(im, fixed, data_range=1):.1f} dB"]
res = {}
for X in (8, 16, 24, 32):
    r, b, ks = promise(im, X); res[X] = r
    lines.append(f"Promise X={X:>2}/255: {b:.2f} bits/px, worst pixel off by {255 * np.abs(r - im).max():.0f}/255, "
                 f"PSNR {psnr(im, r, data_range=1):.1f} dB, numbers kept per block: median {int(np.median(ks))}, "
                 f"smoothest 10% {int(np.percentile(ks, 10))}, edgiest 10% {int(np.percentile(ks, 90))}")
txt = "\n".join(lines); print(txt); open("bh_promise_image_results.txt", "w").write(txt + "\n")

y0, x0, s = 95, 150, 64
fig, ax = plt.subplots(1, 4, figsize=(16, 4.6), dpi=110)
for a, (img, t) in zip(ax, [(im, "Original"), (fixed, "Fixed 4 of 64 (blurs edges)"),
                            (res[24], "Promise: never off > 24/255"), (res[16], "Promise: never off > 16/255")]):
    a.imshow(img[y0:y0 + s, x0:x0 + s], cmap="gray", vmin=0, vmax=1, interpolation="nearest"); a.set_title(t, fontsize=13); a.axis("off")
plt.tight_layout(); plt.savefig("bh_promise_image.png"); print("saved")
