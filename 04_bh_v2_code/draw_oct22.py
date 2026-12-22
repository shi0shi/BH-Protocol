"""Draws 00_START_HERE/oct22_results.png: the Oct 22 morning results on one page (reads bhi_screen_results.txt)."""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, OLD, GREEN = "#2a78d6", "#eb6834", "#b9b7b0", "#2a8f5c"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#d8d6cf", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(13, 9), facecolor="#fcfcfb")
for a in ax.ravel():
    a.set_facecolor("#fcfcfb")

# 1. teacher
a = ax[0, 0]
names = ["CPU teacher\n(Oct 21)", "RTX 3090 teacher\n(your run)"]
avg, worst = [0.05, 0.65], [-0.8, 0.40]
a.bar([0, 1], avg, color=[OLD, BLUE], width=0.5, label="average on clips it never saw")
a.scatter([0, 1], worst, color=ORANGE, zorder=3, s=60, label="worst case")
for i in range(2):
    a.text(i + 0.28, avg[i], f"{avg[i]:+.2f} dB", va="center", color=INK, fontsize=10)
    a.text(i + 0.28, worst[i], f"worst {worst[i]:+.2f}", va="center", color=ORANGE, fontsize=9)
a.axhline(0, color=INK2, lw=1)
a.set_xticks([0, 1]); a.set_xticklabels(names, fontsize=10); a.set_xlim(-0.5, 1.9); a.set_ylim(-1.0, 1.0)
a.set_ylabel("picture gain from the teacher (dB)")
a.legend(frameon=False, fontsize=9, loc="lower right")
a.set_title("1. The teacher now helps on footage it never saw", loc="left", color=INK, fontsize=12, fontweight="bold")
a.text(-0.4, 0.82, "X=12 video: 2.3% smaller AND +0.53 dB\n= about 10% fewer bits for the same picture", color=INK2, fontsize=9)
a.grid(axis="y", color="#ecebe6"); a.set_axisbelow(True)

# 2. mind keyboard
a = ax[0, 1]
labels = ["A fixed\ntree", "C BHT-P\ntree", "D + odds\nfusion", "E + never-\nwrong 95%", "G never-\nwrong 99%"]
v = [0.62, 0.44, 0.31, 3.94, 2.95]; ex = ["0/40", "1/40", "0/40", "40/40", "40/40"]
a.bar(range(5), v, color=[OLD, OLD, OLD, GREEN, GREEN], width=0.6)
for i in range(5):
    a.text(i, v[i] + 0.08, f"{v[i]:.2f}\n{ex[i]} right", ha="center", color=INK, fontsize=9)
a.axhline(6.1, color=INK2, ls="--", lw=1); a.text(4.4, 6.2, "ceiling at this signal", ha="right", color=INK2, fontsize=8.5)
a.set_xticks(range(5)); a.set_xticklabels(labels, fontsize=9); a.set_ylim(0, 7)
a.set_ylabel("correct letters per minute (with BACK)")
a.set_title("2. mind keyboard (SIMULATED brain signals)", loc="left", color=INK, fontsize=12, fontweight="bold")
a.grid(axis="y", color="#ecebe6"); a.set_axisbelow(True)

# 3. screen mode (exact files, real screenshots)
a = ax[1, 0]
rows = []
txt = open(os.path.join(HERE, "bhi_screen_results.txt")).read().splitlines()
for ln in txt:
    m = re.match(r"^(code_dark|code_light|document|table|app_viewer|web_photo)\s+([\d.]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)", ln)
    if m:
        rows.append((m.group(1), *[int(m.group(i).replace(",", "")) for i in (3, 4, 5, 6)]))
w = 0.2
for j, (lab, col) in enumerate((("PNG", OLD), ("WebP lossless", "#7e8ba0"), (".bhi before", "#9fc3ea"), (".bhi screen mode", BLUE))):
    a.bar([i + (j - 1.5) * w for i in range(len(rows))], [r[1 + j] / 1000 for r in rows], w, color=col, label=lab)
a.set_xticks(range(len(rows))); a.set_xticklabels([r[0].replace("_", "\n") for r in rows], fontsize=9)
a.set_ylabel("KB, every pixel exact (lower is better)")
a.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
a.set_title("3. .bhi screen mode on real screenshots", loc="left", color=INK, fontsize=12, fontweight="bold")
a.grid(axis="y", color="#ecebe6"); a.set_axisbelow(True)

# 4. BHT-P fix
a = ax[1, 1]
a.bar([0, 1], [117, 0], color=[ORANGE, GREEN], width=0.5)
a.text(0, 120, "117 WRONG", ha="center", color=INK, fontsize=11); a.text(1, 3, "0 wrong", ha="center", color=INK, fontsize=11)
a.set_xticks([0, 1]); a.set_xticklabels(["frozen mode before\n(match memory kept recording)", "frozen mode fixed"], fontsize=10)
a.set_ylim(0, 140); a.set_ylabel("messages shown wrong (of the next 299)")
a.set_title("4. BHT-P: one lost message, 'frozen' mode", loc="left", color=INK, fontsize=12, fontweight="bold")
a.text(1, 60, "bug found and fixed today;\nfrozen now costs 20.96 B/msg\n(was 20.44)", ha="center", color=INK2, fontsize=9.5)
a.grid(axis="y", color="#ecebe6"); a.set_axisbelow(True)

fig.suptitle("BH, Oct 22 morning: what the jobs showed", fontsize=15, color=INK, x=0.02, ha="left", fontweight="bold")
fig.text(0.02, 0.005, "Also: trainer test spread over every clip/quality/plane, trainer reads from disk (RAM), re-score + BD-rate tools, "
         "real-EEG reader (PhysioNet EDF+), START_HERE status board, Disclosure draft 4.", fontsize=9, color=INK2)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(os.path.join(HERE, "..", "00_START_HERE", "oct22_results.png"), dpi=110, facecolor="#fcfcfb")
print("saved oct22_results.png")
