"""bh_corset_image_test.py - Shio's corset idea on IMAGES (Oct 21, 2026).
Each 8x8 block is turned into 64 "frequency" numbers (DCT, like JPEG). Keep the k BIGGEST numbers
(the big values + where they are). The rest are dropped and filled in two ways:
  SMOOTH (gradient) : dropped numbers = 0, so the block is a smooth blend of what was kept (normal JPEG-style)
  GRAIN  (RNG)      : dropped numbers = seeded random noise with the same total energy as the real ones
                      (costs 4 extra bits per block to send that energy; the receiver repeats the same RNG)
Scores: PSNR (exactness, higher = closer to the real pixels), SSIM (structure match, 1 = perfect),
DETAIL = how much fine detail is left compared with the original (100% = same amount of texture).
Run: python bh_corset_image_test.py   (makes bh_corset_image.png + bh_corset_image_results.txt)
"""
import math
import numpy as np
from scipy.fft import dctn, idctn
from skimage import data, color
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = 8


def blocks(img):
    h, w = (img.shape[0] // B) * B, (img.shape[1] // B) * B
    return img[:h, :w]


def detail(img):  # fine detail = what's left after a 3x3 blur
    return np.mean((img - uniform_filter(img, 3)) ** 2)


def code(img, k, mode, seed=1):
    rng = np.random.default_rng(seed)
    out = np.zeros_like(img)
    for y in range(0, img.shape[0], B):
        for x in range(0, img.shape[1], B):
            c = dctn(img[y:y + B, x:x + B], norm="ortho")
            flat = c.flatten(); ac = np.abs(flat.copy()); ac[0] = np.inf  # always keep the average (DC)
            keep = np.argsort(-ac)[:k + 1]
            mask = np.zeros(64, bool); mask[keep] = True
            new = np.where(mask, np.round(flat * 4) / 4, 0.0)            # kept numbers, quantized
            if mode == "grain":
                drop = ~mask; drop[:6] = False                           # leave the lowest frequencies smooth
                e = np.sqrt(np.sum(flat[drop] ** 2))
                e = 2 ** (round(math.log2(e + 1e-6) * 2) / 2) if e > 1e-3 else 0.0   # 4-bit energy level
                n = rng.normal(size=drop.sum())
                if e > 0 and n.size:
                    new[drop] = n / np.sqrt(np.sum(n ** 2)) * e
            out[y:y + B, x:x + B] = idctn(new.reshape(B, B), norm="ortho")
    return np.clip(out, 0, 1)


def bits(img, k, mode):
    nb = (img.shape[0] // B) * (img.shape[1] // B)
    per = 8 + k * 8 + math.log2(math.comb(63, k)) + (4 if mode == "grain" else 0)
    return nb * per / img.size


lines = []
pics = {}
for name, im in [("Cat (fur)", color.rgb2gray(data.chelsea())), ("Astronaut", color.rgb2gray(data.astronaut())),
                 ("Coffee", color.rgb2gray(data.coffee()))]:
    im = blocks(im.astype(float)); d0 = detail(im)
    lines.append(f"\n{name}  {im.shape[1]}x{im.shape[0]}")
    lines.append(f"{'kept/64':>8} {'mode':>7} {'bits/px':>8} {'PSNR dB':>8} {'SSIM':>6} {'DETAIL':>7}")
    for k in (2, 4, 8):
        for mode in ("smooth", "grain"):
            r = code(im, k, mode)
            lines.append(f"{k:>8} {mode:>7} {bits(im, k, mode):8.2f} {psnr(im, r, data_range=1):8.2f} "
                         f"{ssim(im, r, data_range=1):6.3f} {100 * detail(r) / d0:6.0f}%")
            if name.startswith("Cat") and k == 4:
                pics[mode] = r
        if name.startswith("Cat"):
            pics["orig"] = im

txt = "\n".join(lines); print(txt)
open("bh_corset_image_results.txt", "w").write(txt + "\n")

y0, x0, s = 60, 140, 180   # crop on the cat's fur and face
fig, ax = plt.subplots(1, 3, figsize=(13, 4.8), dpi=130)
for a, (key, title) in zip(ax, [("orig", "Original"), ("smooth", "Corset + SMOOTH fill (gradient)"),
                                ("grain", "Corset + GRAIN fill (seeded RNG)")]):
    a.imshow(pics[key][y0:y0 + s, x0:x0 + s * 1.3 // 1 if False else x0 + int(s * 1.3)], cmap="gray", vmin=0, vmax=1)
    a.set_title(title, fontsize=12); a.axis("off")
fig.suptitle("Same budget: 4 biggest of 64 numbers kept per 8x8 block (about 1 bit per pixel; grain costs 7% more)", fontsize=12)
plt.tight_layout(); plt.savefig("bh_corset_image.png")
print("saved bh_corset_image.png")
