import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bhv_screen as v
fr = np.load("clip.npy")
v.LAST_MODES.clear()
packets, dec, stats = v.encode_clip(fr)
sizes = [len(p) for p in packets]
COL = {0: (80, 80, 80), 1: (60, 200, 90), 2: (120, 120, 160), 3: (70, 130, 230), 4: (230, 70, 60), 5: (240, 160, 40)}
fig = plt.figure(figsize=(18, 11), dpi=100)
ax = fig.add_axes([0.06, 0.62, 0.9, 0.3])
ax.bar(range(1, 100), sizes[1:], color="#1f4e9a")
ax.set_yscale("log"); ax.set_xlim(-1, 100); ax.set_ylim(0.7, 8e4)
ax.bar([0], [sizes[0]], color="#c33")
for x0, x1, t in ((0, 35, "TYPING"), (35, 70, "SCROLLING"), (70, 100, "TERMINAL PRINTING")):
    ax.axvspan(x0 + 0.5, x1 - 0.5, color=("#f3f6ff", "#f3fff5", "#fff7ef")[x0 // 35], zorder=-1)
    ax.text((x0 + x1) / 2, 30000, t, ha="center", fontsize=14, weight="bold")
ax.text(1.5, sizes[0] * 0.6, f"frame 0 (keyframe): {sizes[0]:,} B", fontsize=12, color="#c33", weight="bold")
ax.set_ylabel("bytes per frame (log)", fontsize=13); ax.set_xlabel("frame", fontsize=13)
ax.set_title("BHV screen video: bytes sent for each frame (every pixel exact)", fontsize=17, weight="bold", pad=14)
for k, f in enumerate((20, 55, 95)):
    a = fig.add_axes([0.04 + k * 0.32, 0.04, 0.29, 0.5])
    img = dec[f].astype(float)[..., None] / 255
    mm = np.kron(v.LAST_MODES[f - 1], np.ones((8, 8), int))
    col = np.array([COL[int(x)] for x in range(6)], float)[mm] / 255
    over = np.where((mm == 0)[..., None], img * 0.55, 0.4 * img + 0.6 * col)
    a.imshow(np.clip(over, 0, 1), interpolation="nearest"); a.axis("off")
    a.set_title(f"frame {f}: {sizes[f]:,} bytes", fontsize=14, weight="bold")
fig.text(0.5, 0.005, "dim = SAME (free)    green = MOVED (copied from the last frame)    orange = split into 4x4 pieces    "
         "blue = palette    red = pixel by pixel", ha="center", fontsize=13, weight="bold")
fig.savefig("bhv_screen_view.png", facecolor="white")
print("ok", sizes[:5], sum(sizes))
