"""Draws bh_v2_pipeline.png: how .bhi v2 / .bhv v1 combine every BH picture idea (Oct 21, 2026)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = "Inter"
NAVY, TEAL, TAN, BROWN, PURPLE, GREY, GREEN, ORANGE, RED = "#1F3A5F", "#2A9D8F", "#DDB88A", "#8A5A12", "#5B4B8A", "#555", "#2E7D4F", "#D9811A", "#B3261E"
fig = plt.figure(figsize=(12, 7.2), dpi=170)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 120); ax.set_ylim(0, 72); ax.axis("off")
ax.text(60, 68.5, "BH pictures and video: every idea in one pipeline", ha="center", fontsize=16, fontweight="bold", color=NAVY)
ax.text(60, 65, "The receiver runs the same steps and gets the exact same pixels (whole-number maths only).",
        ha="center", fontsize=9.5, color=GREY)


def box(x, y, w, h, title, body, ec, fc="#FFFFFF", tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5", fc=fc, ec=ec, lw=1.8))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=tc or ec)
    ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=7.4, color="#222", linespacing=1.45)


def arrow(x1, y1, x2, y2, c=NAVY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color=c, lw=1.8))


y, h, w = 36, 22, 20.5
box(2, y, w, h, "1. BASE", "pictures: BH wavelet\n(block-free: no 8x8 grid,\nso nothing to deblock;\ncolour as YCoCg)\n\nvideo: last frame moved\nby motion vectors, or a\nnormal H.264 / AV1 stream", NAVY)
box(26, y, w, h, "2. TEACHER", "learned clean-up filter\n(trained on the RTX 3090)\nwhole-number weights,\nsame result everywhere\n\nused only if it pays\n(library link, by hash)", PURPLE)
box(50, y, w, h, "3. GRAIN", "Shio grain (looks-real):\nblended, strength-matched,\nnone in shadows,\nnone on shapes\n\nlabelled in the file:\n\"texture synthesized\"", ORANGE)
box(74, y, w, h, "4. FIX-UP (promise)", "every pixel more than X\noff gets fixed:\nnever off by more than X,\nwhatever steps 1-3 did\n\ncolour bond, skip flags\n(dark matter), strips", GREEN)
box(98, y, 20, h, "5. FILE", "chunks, each with a\nCRC check (the belt)\n\ndamaged strip: grey\ndamaged base: refused\n\n.bhi picture / .bhv video", BROWN)
for x in (23.5, 47.5, 71.5, 95.5):
    arrow(x, y + h / 2, x + 2, y + h / 2)
ax.text(36.2, y - 2.2, "optional", ha="center", fontsize=7.5, color=PURPLE, style="italic")
ax.text(60.2, y - 2.2, "optional", ha="center", fontsize=7.5, color=ORANGE, style="italic")
ax.text(84.2, y - 2.2, "always (X = 0: exact)", ha="center", fontsize=7.5, color=GREEN, style="italic")

ax.text(2, 28, "Where each earlier test went", fontsize=11, fontweight="bold", color=NAVY)
rows = [("Promise rule per pixel (§80)", "step 4: every pixel within X, checked by the encoder"),
        ("Corset / keep the big values (§76-77)", "step 1: the wavelet keeps the big numbers in each band"),
        ("Every barrier blends / deblock (§79)", "replaced by step 1: a block-free base has no barriers"),
        ("Shio grain rules (§78)", "step 3, and it can never break the promise (step 4 checks it)"),
        ("Colour bond (§82, BH Atom rule B3)", "steps 1 + 4: used only when the measured saving pays"),
        ("Skip / change / fresh blocks (§81)", "video: skip flags = dark matter, motion copy = change, keyframe = core"),
        ("Hologram fragments, survival dial (§83)", "step 5: strips that each carry their own check")]
for i, (a, b) in enumerate(rows):
    yy = 24.5 - i * 3.1
    ax.text(3, yy, a, fontsize=8.2, color=NAVY, fontweight="bold")
    ax.text(40, yy, b, fontsize=8.2, color="#222")
plt.savefig("bh_v2_pipeline.png")
print("saved bh_v2_pipeline.png")
