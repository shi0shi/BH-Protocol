import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
pics = np.load("pics.npy", allow_pickle=True)[0]
crops = {"space (Hubble)": (slice(200, 328), slice(190, 318)), "screen (code editor)": (slice(40, 168), slice(100, 228))}
fig, axes = plt.subplots(2, 4, figsize=(16, 9.4), dpi=100, gridspec_kw=dict(hspace=0.18, wspace=0.04))
for r, (name, (orig, outs)) in enumerate(pics.items()):
    cy, cx = crops[name]
    panels = [("ORIGINAL", orig)] + outs
    for c, (title, im) in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(im[cy, cx], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=14, weight="bold", color="#1f4e9a" if "BH" in title else "black")
    axes[r, 0].set_ylabel(name.upper(), fontsize=14, weight="bold")
fig.suptitle("Same file size, zoomed in:  BH 32-bit plane+edge nodes  vs  JPEG  vs  AVIF", fontsize=17, weight="bold")
fig.subplots_adjust(left=0.04, right=0.99, top=0.9, bottom=0.01)
fig.savefig("plane32_compare.png", facecolor="white")
print("ok")
