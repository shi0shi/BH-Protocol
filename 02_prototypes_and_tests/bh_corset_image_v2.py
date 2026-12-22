"""bh_corset_image_v2.py - Shio's grain rules (Oct 21, 2026), on top of bh_corset_image_test.py.
ELIJAH GRAIN = the grain layer, then:
  1. BLEND: each grain value is blended with its neighbours (small blur), so grain is soft, not salt-and-pepper
  2. STRENGTH: turned down so the detail level lands near the original (target 100%)
  3. NO GRAIN IN DARK SHADOWS: pixels darker than 15% brightness get none
  4. NO GRAIN ON GEOMETRIC / FLAT THINGS: blocks whose detail is almost all in the kept big numbers
     (clean edges, shapes, text) get none
Scores as before: PSNR / SSIM (exactness) and DETAIL (texture amount vs original, 100% = same).
"""
import numpy as np
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter
from skimage import data, color
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bh_corset_image_test as v1

B = 8


def geometric_mask(img, k):
    m = np.zeros_like(img)
    for y in range(0, img.shape[0], B):
        for x in range(0, img.shape[1], B):
            c = np.abs(dctn(img[y:y + B, x:x + B], norm="ortho").flatten()); c[0] = 0
            s = np.sort(c ** 2)[::-1]
            kept, dropped = s[:k].sum(), s[k:].sum()
            m[y:y + B, x:x + B] = 1.0 if dropped < 0.15 * (kept + 1e-9) else 0.0   # clean shape/edge block
    return m


def elijah(img, k):
    smooth = v1.code(img, k, "smooth"); grain = v1.code(img, k, "grain") - smooth
    g = gaussian_filter(grain, 0.7)                                     # 1. blend with neighbours
    allow = (smooth > 0.15).astype(float) * (1 - geometric_mask(img, k))  # 3 + 4
    g *= allow
    target = v1.detail(img) - v1.detail(smooth)                          # 2. only add the detail that's missing
    got = v1.detail(smooth + g) - v1.detail(smooth)
    if got > 0 and target > 0:
        g *= np.sqrt(target / got)
    return np.clip(smooth + g, 0, 1), allow.mean()


lines = []; pics = {}
for name, im in [("Cat (fur)", color.rgb2gray(data.chelsea())), ("Astronaut", color.rgb2gray(data.astronaut())),
                 ("Coffee", color.rgb2gray(data.coffee()))]:
    im = v1.blocks(im.astype(float)); d0 = v1.detail(im)
    lines.append(f"\n{name}   (k = 4 kept of 64, about 1 bit per pixel)")
    lines.append(f"{'fill':>14} {'PSNR dB':>8} {'SSIM':>6} {'DETAIL':>7}")
    for mode in ("smooth", "grain", "elijah"):
        if mode == "elijah":
            r, frac = elijah(im, 4)
        else:
            r = v1.code(im, 4, mode)
        lines.append(f"{mode:>14} {psnr(im, r, data_range=1):8.2f} {ssim(im, r, data_range=1):6.3f} {100 * v1.detail(r) / d0:6.0f}%"
                     + (f"   (grain allowed on {100 * frac:.0f}% of the picture)" if mode == "elijah" else ""))
        if name.startswith("Cat"):
            pics[mode] = r
    if name.startswith("Cat"):
        pics["orig"] = im
txt = "\n".join(lines); print(txt)
open("bh_corset_image_v2_results.txt", "w").write(txt + "\n")

y0, x0, s = 60, 140, 180
fig, ax = plt.subplots(1, 4, figsize=(17, 4.6), dpi=120)
for a, (key, title) in zip(ax, [("orig", "Original"), ("smooth", "Smooth fill"), ("grain", "Plain RNG grain"),
                                ("elijah", "Shio grain (blend + rules)")]):
    a.imshow(pics[key][y0:y0 + s, x0:x0 + int(s * 1.3)], cmap="gray", vmin=0, vmax=1)
    a.set_title(title, fontsize=13); a.axis("off")
fig.suptitle("Same budget (4 of 64 numbers kept per 8x8 block, about 1 bit per pixel)", fontsize=12)
plt.tight_layout(); plt.savefig("bh_corset_image_v2.png"); print("saved")
