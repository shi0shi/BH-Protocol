import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
pics = np.load("screen_pics.npy", allow_pickle=True)[0]
crops = {"code editor (dark)": (slice(40, 168), slice(100, 260)), "document (light)": (slice(60, 188), slice(20, 180))}
COL = np.array([[90, 90, 90], [60, 200, 90], [70, 130, 230], [230, 70, 60]], float)   # flat copy palette pixels
fig, axes = plt.subplots(2, 5, figsize=(21, 7.6), dpi=100, gridspec_kw=dict(hspace=0.2, wspace=0.04))
for r, (name, (orig, outs, mm)) in enumerate(pics.items()):
    cy, cx = crops[name]
    panels = [("ORIGINAL", orig)] + [(t, d) for t, d in outs if not t.startswith("JPEG")] + \
             [(t, d) for t, d in outs if t.startswith("JPEG")]
    for c, (title, im) in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(im[cy, cx], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, fontsize=13, weight="bold", color="#1f4e9a" if title.startswith("BH") else "black")
    ax = axes[r, 4]
    o = orig[cy, cx].astype(float)[..., None] / 255
    m = np.where(mm[cy, cx] == 4, 3, mm[cy, cx])          # (split never stays in the map)
    ax.imshow(np.clip(0.45 * o + 0.55 * COL[m] / 255, 0, 1), interpolation="nearest")
    ax.set_title("WHAT BH SENT", fontsize=13, weight="bold", color="#1f4e9a")
    for a in axes[r]:
        a.set_xticks([]); a.set_yticks([])
    axes[r, 0].set_ylabel(name.upper(), fontsize=13, weight="bold")
fig.text(0.5, 0.015, "WHAT BH SENT:   gray = one color    green = COPY of something already sent    "
         "blue = a few shades (palette)    red = pixel by pixel", ha="center", fontsize=14, weight="bold")
fig.suptitle("Screens, same file size, zoomed in:  BH (every pixel exact)  vs  AVIF  vs  JPEG", fontsize=17, weight="bold")
fig.subplots_adjust(left=0.03, right=0.99, top=0.88, bottom=0.07)
fig.savefig("screen_compare.png", facecolor="white")
print("ok")
