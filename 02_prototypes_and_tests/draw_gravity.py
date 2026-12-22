#!/usr/bin/env python3
"""Draws Shio's information-gravity model: core, description, belt, fragments, dark matter."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

out = sys.argv[1] if len(sys.argv) > 1 else "bh_gravity_model.png"
fig, ax = plt.subplots(figsize=(11, 8.2))
ax.set_xlim(-11, 11)
ax.set_ylim(-8.2, 8.2)
ax.set_aspect("equal")
ax.axis("off")

# dark matter halo
for r, a in [(7.6, 0.05), (6.9, 0.06)]:
    ax.add_patch(Circle((0, 0), r, color="#5b4b8a", alpha=a, lw=0))
ax.add_patch(Circle((0, 0), 7.6, fill=False, ls=(0, (2, 3)), color="#5b4b8a", lw=1.4))
# belt
ax.add_patch(Circle((0, 0), 5.2, fill=False, color="#d08c2a", lw=10, alpha=0.55))
for i in range(24):
    import math
    a = 2 * math.pi * i / 24
    ax.add_patch(Circle((5.2 * math.cos(a), 5.2 * math.sin(a)), 0.16, color="#8a5a12"))
# description ring
ax.add_patch(Circle((0, 0), 3.4, color="#2a9d8f", alpha=0.22, lw=0))
ax.add_patch(Circle((0, 0), 3.4, fill=False, color="#2a9d8f", lw=1.5))
# core
ax.add_patch(Circle((0, 0), 1.5, color="#1d3557"))
ax.text(0, 0.15, "CORE", color="white", ha="center", va="center", fontsize=15, weight="bold")
ax.text(0, -0.55, "what it IS", color="white", ha="center", va="center", fontsize=9)
ax.text(0, 2.45, "DESCRIPTION", color="#1f6f66", ha="center", fontsize=11, weight="bold")
ax.text(0, -2.75, "what changed / details", color="#1f6f66", ha="center", fontsize=9)

# fragments flying off
for (x, y) in [(8.6, 3.2), (9.3, 0.4), (8.4, -2.6)]:
    ax.add_patch(Circle((x, y), 0.55, color="#2a9d8f", alpha=0.3))
    ax.add_patch(Circle((x, y), 0.22, color="#1d3557"))
ax.add_patch(FancyArrowPatch((5.9, 1.2), (8.0, 2.9), arrowstyle="-|>", mutation_scale=14, color="#555"))

def note(x, y, title, body, color, ha="left"):
    ax.text(x, y, title, fontsize=11, weight="bold", color=color, ha=ha, va="top")
    ax.text(x, y - 0.55, body, fontsize=8.6, color="#333", ha=ha, va="top", linespacing=1.35)

note(-10.8, 7.9, "DARK MATTER  (tested Oct 19)",
     "What the receiver knows WITHOUT being told:\nthe shared library, the shared guess, the rules.\n"
     "Silence = 'the guess is still right', proven by\na counter + heartbeat. Pump data: 71% fewer packets.", "#5b4b8a")
note(-10.8, -4.2, "BELT  (your 'knights' shield)",
     "Protection AROUND the core: Hamming per node,\ncounter, check/seal, freeze + resend.\n"
     "Tested Oct 19: self-correction + never-wrong\n= 0 wrong, 0 lost on every link.", "#8a5a12")
note(10.8, 7.9, "FRAGMENTS  (tested Oct 17)",
     "Every piece carries its own core, so any\npiece alone still shows the whole thing\n"
     "(blurry but true). Hologram test: 1 of 4\npackets = 29 dB vs 15 dB for tiles.", "#1f6f66", ha="right")
note(10.8, -4.2, "WHERE IT IS IN BH",
     "Core = the STACK node / keyframe (state).\nDescription = bubbles + updates (changes).\n"
     "This is 'Information Gravity': the core pulls\nthe details to it, and they fall back to it.", "#1d3557", ha="right")
ax.set_title("Information Gravity: how Shio wants BH information to organize itself", fontsize=13, pad=4)
fig.tight_layout()
fig.savefig(out, dpi=110)
