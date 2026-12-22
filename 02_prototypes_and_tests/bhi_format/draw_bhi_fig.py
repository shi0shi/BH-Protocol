import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
plt.rcParams["font.family"] = "Inter"
NAVY, TEAL, TAN, PURPLE, GREY, RED, GREEN = "#1F3A5F", "#2A9D8F", "#DDB88A", "#5B4B8A", "#555", "#B3261E", "#3C8D2F"
fig = plt.figure(figsize=(12, 8.2), dpi=160); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 120); ax.set_ylim(0, 82); ax.axis("off")
ax.text(60, 78.5, ".bhi: the BH Image file", ha="center", fontsize=18, fontweight="bold", color=NAVY)

# 1. file layout
ax.text(3, 72, "1. What's inside the file", fontsize=12.5, fontweight="bold", color=NAVY)
parts = [("signature\n8 bytes", 11, "#E8E8E8"), ("HEAD\nsize, mode, X", 16, "#CFE3F7"), ("PROM\nthe promise\nin words", 15, "#EFE6FA"),
         ("META\nnotes\n(optional)", 13, "#F3F3F3"), ("DATA\nthe coded pixels", 40, "#D8F0D2"), ("END", 9, "#E8E8E8")]
x = 3
for t, w, c in parts:
    ax.add_patch(Rectangle((x, 58), w, 10, fc=c, ec="#333", lw=1.1)); ax.text(x + w / 2, 63, t, ha="center", va="center", fontsize=8.6)
    x += w
ax.text(3, 54.6, "Every chunk = [length][4-letter type][data][check (CRC-32)]  <- the BELT. A damaged chunk = the file is refused, never shown wrong.",
        fontsize=8.8, color=GREY)
ax.text(3, 51.6, "Tested: 300 single flipped bits anywhere in the file -> 300 refused, 0 shown wrong. A cut-off file is refused too.", fontsize=8.8, color=GREEN)

# 2. one pixel
ax.text(3, 45, "2. How one pixel is sent", fontsize=12.5, fontweight="bold", color=NAVY)
cells = {(0, 1): "c", (1, 1): "b", (2, 1): "d", (0, 0): "a", (1, 0): "?"}
for (cx, cy), t in cells.items():
    col = "#FFE3B3" if t == "?" else "#CFE3F7"
    ax.add_patch(Rectangle((5 + cx * 6, 26 + cy * 6), 6, 6, fc=col, ec="#333")); ax.text(8 + cx * 6, 29 + cy * 6, t, ha="center", va="center", fontsize=12, fontweight="bold")
ax.text(5, 22.5, "a b c d = neighbours the\nreceiver already has", fontsize=8.4, color=GREY)
steps = ["GUESS it from a, b, c (dark matter: free)",
         "MISS = real value - guess",
         "EXACT: send the miss -> bit-for-bit",
         "PROMISE: round the miss to steps of 2X+1\n     -> never off by more than X",
         "PACK the miss with a learning coder\n     (calm areas expect tiny misses)"]
for i, s_ in enumerate(steps):
    ax.text(26, 41 - i * 4.3, f"{i + 1}.  {s_}", fontsize=9.4, color="#222", va="top")

# 3. colour bond
ax.text(3, 15, "3. Colour BOND (your bonding idea)", fontsize=12.5, fontweight="bold", color=NAVY)
for i, (c, lab) in enumerate([("#4CAF50", "G first"), ("#E53935", "R rides on G"), ("#1E88E5", "B rides on G")]):
    ax.add_patch(FancyBboxPatch((5 + i * 17, 4), 14, 7, boxstyle="round,pad=0.3", fc=c, ec="none", alpha=.85))
    ax.text(12 + i * 17, 7.5, lab, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
ax.text(58, 9.5, "Light and shadow hit all three colours together, so red and blue reuse\ngreen's miss and only send how they differ.  Saves 7-21% on colour pictures.",
        fontsize=9, color="#222", va="center")

# results box
ax.add_patch(FancyBboxPatch((76, 20), 41, 27, boxstyle="round,pad=0.5", fc="#F7F9FC", ec=NAVY, lw=1.2))
ax.text(96.5, 44, "Results (Oct 21)", ha="center", fontsize=11.5, fontweight="bold", color=NAVY)
res = ["EXACT: 15-44% smaller than PNG", "(your carpet frame: 56% of PNG)", "about 9% bigger than WebP-lossless (Google)",
       "", "PROMISE X=4: 34-39% of PNG", "JPEG at the same size: worst pixel", "off by 10-21 (BH: never more than 4)",
       "", "Speed: 1080p frame in about 0.3 s (C)"]
for i, s in enumerate(res):
    ax.text(79, 40 - i * 2.4, s, fontsize=8.8, color="#222")
plt.savefig("bhi_format.png"); print("ok")
