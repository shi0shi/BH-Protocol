"""Draws bh_atom_model.png for the BH Atom rulebook, draft 2 (Oct 21, 2026).
Run from 00_START_HERE:  python ../02_prototypes_and_tests/draw_atom_fig.py
Draft 2: stacking is inside the core; field = bubble nodes that name their core; bonds = declared links between
particles; dependency policy instead of absolute isolation; temperature = prediction cost under a stated predictor.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams["font.family"] = "Inter"
NAVY, TEAL, TEALBG, TAN, BROWN, PURPLE, GREY = "#1F3A5F", "#2A9D8F", "#C3DCE0", "#DDB88A", "#8A5A12", "#5B4B8A", "#555"
HOT, WARM, COLD, RED, GREEN = "#D9572B", "#E9A23B", "#3C7FB8", "#B3261E", "#2E7D4F"

fig = plt.figure(figsize=(12, 9.6), dpi=170)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 120); ax.set_ylim(0, 96); ax.axis("off")
ax.text(60, 93, "BH Atom (draft 2): how BH data organizes itself", ha="center", fontsize=17, fontweight="bold", color=NAVY)


def title(x, y, t, s):
    ax.text(x, y, t, fontsize=12.5, fontweight="bold", color=NAVY)
    ax.text(x, y - 2.6, s, fontsize=8.4, color=GREY, va="top", linespacing=1.4)


def particle(x, y, r, label, field=0, small=False, dm=True, belt=True):
    if dm:
        ax.add_patch(Circle((x, y), r * 2.0, fc="#F1EFF7", ec=PURPLE, ls=(0, (2, 2)), lw=1))
    if belt:
        ax.add_patch(Circle((x, y), r * 1.35, fc="none", ec=TAN, lw=3.5 if not small else 2.5))
    ax.add_patch(Circle((x, y), r, fc=NAVY, ec="none"))
    ax.text(x, y, label, ha="center", va="center", color="white", fontsize=7.5 if small else 9, fontweight="bold")
    import math
    pts = []
    for i in range(field):
        a = math.radians(30 + i * (300 / max(field, 1)))
        fx, fy = x + math.cos(a) * r * 2.6, y + math.sin(a) * r * 2.6
        ax.plot([x + math.cos(a) * r, fx - math.cos(a) * r * 0.45], [y + math.sin(a) * r, fy - math.sin(a) * r * 0.45],
                color=TEAL, lw=1.1)
        ax.add_patch(Circle((fx, fy), r * 0.45, fc=TEALBG, ec=TEAL, lw=1.1))
        pts.append((fx, fy))
    return pts


# ---------- 1. Particle ----------
title(2, 86, "1. PARTICLE", "one core (stacking happens INSIDE it)\n+ field nodes (bubbles) that each name their core.\nA field node alone is invalid: rejected.")
cx, cy = 19, 62
ax.add_patch(Circle((cx, cy), 13.5, fc="#F1EFF7", ec=PURPLE, ls=(0, (2, 2)), lw=1))
ax.add_patch(Circle((cx, cy), 7.6, fc="none", ec=TAN, lw=4))
ax.add_patch(Circle((cx, cy), 6.2, fc=NAVY, ec="none"))
for i, t in enumerate(("instruction", "target", "state")):
    ax.add_patch(Rectangle((cx - 4.2, cy + 2.6 - i * 2.6), 8.4, 2.1, fc="#2E5585", ec="white", lw=0.6))
    ax.text(cx, cy + 3.65 - i * 2.6, t, ha="center", va="center", color="white", fontsize=6.6)
ax.text(cx, cy - 5.2, "CORE (stacked)", ha="center", color="white", fontsize=6.6, fontweight="bold")
import math
for a in (25, 145, 265):
    r = math.radians(a)
    fx, fy = cx + math.cos(r) * 11, cy + math.sin(r) * 11
    ax.plot([cx + math.cos(r) * 7.6, fx - math.cos(r) * 1.8], [cy + math.sin(r) * 7.6, fy - math.sin(r) * 1.8], color=TEAL, lw=1.4)
    ax.add_patch(Circle((fx, fy), 1.8, fc=TEALBG, ec=TEAL, lw=1.2))
    ax.text(fx, fy, "F", ha="center", va="center", fontsize=7, color=TEAL, fontweight="bold")
ax.text(31, 74.5, "field node (bubble):\ndescribes or changes the core,\ncarries a tag of its core", fontsize=7, color=TEAL)
ax.text(25, 44.2, "link guard: a field whose core tag\ndoesn't match is refused", fontsize=7, color=TEAL)
ax.text(2, 40.2, "belt (tan): Hamming, counter, seal, resend; dark matter (dashed): what both sides know", fontsize=7, color=BROWN)

# ---------- 2. Molecule ----------
title(42, 86, "2. MOLECULE = particles + bonds", "a bond is a declared link (a dyad, like the swarm):\nit explains, fixes or supplies what the other needs.\nBond only if the measured saving beats its cost.")
P = [(51, 66), (64, 71), (64, 57)]
for (x1, y1), (x2, y2) in ((P[0], P[1]), (P[0], P[2])):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-", color=GREEN, lw=2.4, ls=(0, (4, 2))))
for (x, y), lab in zip(P, ("G", "R", "B")):
    particle(x, y, 2.4, lab, field=0, small=True, dm=False)
ax.text(70, 66, "colour bond:\nred and blue lean\non green", fontsize=7.4, color=GREEN)
ax.add_patch(FancyBboxPatch((43.5, 44.5), 35, 8, boxstyle="round,pad=0.3", fc="#EEF6F0", ec=GREEN, lw=1))
ax.text(61, 48.5, "tested Oct 21: photos save 8.5-59%  -> bond\nunrelated channels cost 21%  -> refused\nhot green + cold red/blue cost 56%  -> evaporates",
        ha="center", va="center", fontsize=7.2, color=GREEN)

# ---------- 3. Dependency policy ----------
title(83, 86, "3. DEPENDENCY POLICY", "a molecule may point only at:\ninside itself, the shared library,\nor links declared up front (with a check).")
ax.add_patch(FancyBboxPatch((84, 56), 13, 13, boxstyle="round,pad=0.4", fc="#E8F3F1", ec=TEAL, lw=1.4))
ax.text(90.5, 66.5, "molecule A", ha="center", fontsize=7.5, color=NAVY, fontweight="bold")
particle(87.5, 61, 1.6, "", small=True, dm=False, belt=False); particle(93.5, 61, 1.6, "", small=True, dm=False, belt=False)
ax.plot([89.1, 91.9], [61, 61], color=NAVY, lw=1.5)
ax.add_patch(FancyBboxPatch((104, 56), 13, 13, boxstyle="round,pad=0.4", fc="#E8F3F1", ec=TEAL, lw=1.4))
ax.text(110.5, 66.5, "molecule B", ha="center", fontsize=7.5, color=NAVY, fontweight="bold")
particle(110.5, 61, 1.6, "", small=True, dm=False, belt=False)
ax.add_patch(FancyArrowPatch((97.6, 63), (103.6, 63), arrowstyle="-|>", mutation_scale=10, color=GREEN, lw=1.6))
ax.text(100.6, 64.3, "declared", ha="center", fontsize=6.8, color=GREEN)
ax.add_patch(FancyArrowPatch((97.6, 58.5), (103.6, 58.5), arrowstyle="-|>", mutation_scale=10, color=RED, lw=1.6, ls=(0, (2, 2))))
ax.text(100.6, 52.6, "hidden:\nrejected", ha="center", fontsize=6.8, color=RED)
ax.add_patch(FancyBboxPatch((84, 44.5), 14, 5, boxstyle="round,pad=0.3", fc="#FDF3E3", ec=BROWN, lw=1))
ax.text(91, 47, "shared library\nread-only, by hash", ha="center", va="center", fontsize=6.8, color=BROWN)
ax.add_patch(FancyArrowPatch((90.5, 55.6), (90.5, 50.2), arrowstyle="-|>", mutation_scale=10, color=BROWN, lw=1.2))
ax.text(84, 40.6, "test (picture strips, 10% lost): declared links 0 wrong (but a lost\nstrip greys the chain: keep chains short); hidden links 41.5% wrong", fontsize=6.9, color=GREY)

ax.plot([2, 118], [37.5, 37.5], color="#DDD", lw=1)

# ---------- 4. Temperature ----------
ax.text(2, 34, "4. TEMPERATURE = how many bits a reading costs under a NAMED predictor (fading average)", fontsize=12, fontweight="bold", color=NAVY)
boxes = [(2, HOT, "HOT", "costly to predict", "FLAT: every value,\nevery packet"),
         (26, WARM, "WARM", "sometimes misses", "CHANGES FROM THE CORE:\nheals on the next packet"),
         (50, COLD, "COLD", "almost never misses", "DARK MATTER:\nsilent + heartbeat")]
for x, c, t, s, d in boxes:
    ax.add_patch(FancyBboxPatch((x, 7), 21, 22, boxstyle="round,pad=0.4", fc="white", ec=c, lw=2))
    ax.text(x + 10.5, 26, t, ha="center", fontsize=11, fontweight="bold", color=c)
    ax.text(x + 10.5, 23, s, ha="center", fontsize=7.6, color=GREY)
    ax.text(x + 10.5, 12, d, ha="center", fontsize=7.8, color="#222", linespacing=1.5)
import numpy as np
rng = np.random.default_rng(3)
for i in range(9):
    ax.add_patch(Circle((5 + rng.random() * 15, 16 + rng.random() * 4.5), 0.9, fc=HOT, ec="none", alpha=0.85))
for i in range(8):
    ax.add_patch(Circle((30 + (i % 4) * 4 + rng.random(), 16.5 + (i // 4) * 2.8 + rng.random() * 0.6), 0.9, fc=WARM, ec="none"))
for i in range(4):
    for j in range(2):
        ax.add_patch(Circle((54 + i * 4.3, 16.5 + j * 3), 0.9, fc=COLD, ec="none"))
ax.add_patch(FancyBboxPatch((75, 19), 43, 10, boxstyle="round,pad=0.4", fc="#EEF3FA", ec=COLD, lw=1.4))
ax.text(96.5, 24, "CHEAPEST WAY WINS (no fixed lines)\nmode said out loud: written in each core packet.\nTested: a receiver that guessed the mode showed 4% wrong.",
        ha="center", va="center", fontsize=7.6, color=NAVY, linespacing=1.45)
ax.add_patch(FancyBboxPatch((75, 7), 43, 9.5, boxstyle="round,pad=0.4", fc="#EEF6F0", ec=GREEN, lw=1.4))
ax.text(96.5, 11.75, "P4 FIXED (moon-base panel, 10% lost): changes measured from\nthe core: 89.6% right vs flat 90.1%, 2x smaller, 0 wrong",
        ha="center", va="center", fontsize=7.6, color=GREEN, linespacing=1.45)
ax.text(60, 2.2, "Physics words are pictures only. In every state the never-wrong rule holds: a reading BH can't prove turns grey, never wrong.",
        ha="center", fontsize=8, color=GREY, style="italic")
plt.savefig("bh_atom_model.png")
print("saved bh_atom_model.png")
