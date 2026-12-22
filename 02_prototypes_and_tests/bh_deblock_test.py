"""bh_deblock_test.py - Shio's "every barrier blends" idea (Oct 21, 2026): fix the blocky 8x8 edges.
DEBLOCK: only pixels next to a block border are blended with their neighbours across the border, and only
when the step there is small (a real edge, like an eye outline, is a big step and is left alone).
BLOCKY = average jump across block borders divided by the average jump inside blocks (1.0 = no visible grid).
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage import data, color
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    import bh_corset_image_test as v1
    import bh_corset_image_v2 as v2

B = 8

def blocky(img):
    dx = np.abs(np.diff(img, axis=1)); dy = np.abs(np.diff(img, axis=0))
    bx = dx[:, B - 1::B].mean(); by = dy[B - 1::B, :].mean()
    ix = np.delete(dx, np.s_[B - 1::B], axis=1).mean(); iy = np.delete(dy, np.s_[B - 1::B], axis=0).mean()
    return (bx + by) / (ix + iy)

def deblock(img, edge=0.12):
    soft = gaussian_filter(img, 1.2)
    w = np.zeros_like(img)
    for off, wt in ((0, 1.0), (1, 0.6), (-1, 0.6), (2, 0.25), (-2, 0.25)):
        for c in range(B, img.shape[1], B):
            j = c - 1 + off if off <= 0 else c + off - 1
            if 0 <= j < img.shape[1]:
                step = np.abs(img[:, c] - img[:, c - 1])
                w[:, j] = np.maximum(w[:, j], wt * (step < edge))
        for r in range(B, img.shape[0], B):
            i = r - 1 + off if off <= 0 else r + off - 1
            if 0 <= i < img.shape[0]:
                step = np.abs(img[r, :] - img[r - 1, :])
                w[i, :] = np.maximum(w[i, :], wt * (step < edge))
    return w * soft + (1 - w) * img

lines = []; pics = {}
for name, im in [("Cat (fur)", color.rgb2gray(data.chelsea())), ("Astronaut", color.rgb2gray(data.astronaut())),
                 ("Coffee", color.rgb2gray(data.coffee()))]:
    im = v1.blocks(im.astype(float))
    sm = v1.code(im, 4, "smooth"); el, _ = v2.elijah(im, 4)
    db = deblock(sm); g = el - sm                                      # Shio's grain layer on its own
    t = v1.detail(im) - v1.detail(db); got = v1.detail(db + g) - v1.detail(db)
    g2 = g * (np.sqrt(t / got) if got > 0 and t > 0 else 1.0)
    vers = {"smooth": sm, "smooth+deblock": db, "elijah grain": el, "deblock, then grain": np.clip(db + g2, 0, 1)}
    lines.append(f"\n{name}  (4 of 64 kept, about 1 bit per pixel; original BLOCKY = {blocky(im):.2f})")
    lines.append(f"{'version':>20} {'PSNR dB':>8} {'SSIM':>6} {'BLOCKY':>7} {'DETAIL':>7}")
    for k, r in vers.items():
        lines.append(f"{k:>20} {psnr(im, r, data_range=1):8.2f} {ssim(im, r, data_range=1):6.3f} {blocky(r):7.2f} "
                     f"{100 * v1.detail(r) / v1.detail(im):6.0f}%")
    if name.startswith("Cat"):
        pics = dict(orig=im, **vers)
txt = "\n".join(lines); print(txt); open("bh_deblock_results.txt", "w").write(txt + "\n")

y0, x0, s = 95, 150, 64   # zoomed into the left eye + fur, shown big so the blocks are visible
fig, ax = plt.subplots(1, 5, figsize=(20, 4.6), dpi=110)
for a, key in zip(ax, ["orig", "smooth", "smooth+deblock", "elijah grain", "deblock, then grain"]):
    a.imshow(pics[key][y0:y0 + s, x0:x0 + s], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    a.set_title({"orig": "Original"}.get(key, key), fontsize=14); a.axis("off")
fig.suptitle("Zoomed in (64x64 pixels shown big). Same bits for all four versions; deblocking costs 0 extra bits", fontsize=13)
plt.tight_layout(); plt.savefig("bh_deblock.png"); print("saved")
