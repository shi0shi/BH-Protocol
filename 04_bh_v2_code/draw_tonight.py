import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, OLD = "#2a78d6", "#eb6834", "#b9b7b0"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#d8d6cf", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(13, 8.6), facecolor="#fcfcfb")
for a in ax.ravel(): a.set_facecolor("#fcfcfb")

# A: text
a = ax[0, 0]
names = ["GSM 7-bit (real SMS)", "BHT v4 nodes", "BHT stream + profile\n(best before tonight)",
         "BHT-P frozen\n(every message alone)", "BHT-P stream + profile"]
vals = [64.71, 42.44, 31.29, 20.44, 19.73]
cols = [OLD, OLD, OLD, BLUE, BLUE]
y = range(len(names))[::-1]
a.barh(list(y), vals, color=cols, height=0.62)
for yy, v in zip(y, vals): a.text(v + 1, yy, f"{v:.1f}", va="center", color=INK, fontsize=10)
a.set_yticks(list(y)); a.set_yticklabels(names, fontsize=9.5)
a.set_xlim(0, 75); a.set_xlabel("bytes per text message (lower is better)")
a.set_title("1. Text: BHT-P is 37% smaller than the best BHT", loc="left", color=INK, fontsize=12, fontweight="bold")
a.grid(axis="x", color="#ecebe6"); a.set_axisbelow(True)

# B: survival
a = ax[0, 1]
a.bar([0, 1], [0, 98], color=[OLD, BLUE], width=0.55)
a.text(0, 3, "0%", ha="center", color=INK, fontsize=12); a.text(1, 100, "98%", ha="center", color=INK, fontsize=12)
a.set_xticks([0, 1]); a.set_xticklabels([".bhi before tonight", ".bhi --survive"], fontsize=10)
a.set_ylim(0, 112); a.set_ylabel("% still showing a true picture")
a.set_title("2. One damaged byte in a picture file", loc="left", color=INK, fontsize=12, fontweight="bold")
a.text(0.28, 52, "0 wrong pixels either way.\n--survive costs 0.5-1.9% more bytes;\nlost parts are shown blurry,\nwith how far off they can be", ha="center", color=INK2, fontsize=9.5)
a.grid(axis="y", color="#ecebe6"); a.set_axisbelow(True)

# C: two layers
a = ax[1, 0]
designs = ["nothing", "belt only\n(per node)", "electric field\nonly", "both layers"]
grey = [10.00, 10.03, 41.54, 21.55]; wrong = [10.04, 8.17, 0.0, 0.0]
x = range(4); w = 0.36
a.bar([i - w / 2 - 0.01 for i in x], grey, w, color=BLUE, label="grey (unknown, shown as unknown)")
a.bar([i + w / 2 + 0.01 for i in x], wrong, w, color=ORANGE, label="WRONG (shown as if true)")
for i in x:
    a.text(i - w / 2 - 0.01, grey[i] + 1, f"{grey[i]:.0f}%", ha="center", fontsize=9, color=INK)
    a.text(i + w / 2 + 0.01, wrong[i] + 1, f"{wrong[i]:.1f}%" if wrong[i] else "0", ha="center", fontsize=9, color=INK)
a.set_xticks(list(x)); a.set_xticklabels(designs, fontsize=9.5)
a.set_ylabel("% of readings"); a.set_ylim(0, 50)
a.legend(frameon=False, fontsize=9, loc="upper left")
a.set_title("3. Two protection layers (10% loss + flipped bits)", loc="left", color=INK, fontsize=12, fontweight="bold")
a.grid(axis="y", color="#ecebe6"); a.set_axisbelow(True)

# D: library
a = ax[1, 1]
labels = ["shapes library\n(your 31 primitives)", "learned library\n(same 27,931 slots)"]
v = [2.4, 0.4]
a.bar([0, 1], v, color=[OLD, BLUE], width=0.5)
for i, vv in enumerate(v): a.text(i, vv + 0.08, f"+{vv:.1f}%", ha="center", fontsize=11, color=INK)
a.axhline(0, color=INK2, lw=1)
a.text(-0.45, -0.22, ".bhi v2 = 0", color=INK2, fontsize=9, ha="left")
a.set_xticks([0, 1]); a.set_xticklabels(labels, fontsize=10); a.set_xlim(-0.5, 1.5)
a.set_ylim(-0.3, 3.8); a.set_ylabel("extra bytes vs .bhi v2, same promise + quality (%)")
a.set_title("4. Your picture library idea (§94), photos", loc="left", color=INK, fontsize=12, fontweight="bold")
a.text(0.5, 3.2, "learned beat shapes in 14 of 14 tests;\nneither beat the wavelet base yet", ha="center", color=INK2, fontsize=9.5)
a.grid(axis="y", color="#ecebe6"); a.set_axisbelow(True)

fig.suptitle("BH, Oct 21 night: what the jobs showed", fontsize=15, color=INK, x=0.02, ha="left", fontweight="bold")
fig.text(0.02, 0.005, "Also tonight: .bhv change pictures (+0.3 to +3.3 dB, better for its size 7 of 8), mode map only on change (T4 pass), "
         "crystals saved 12% (predicted 30%), BH OS script checked, viewer plays native .bhv.", fontsize=9, color=INK2)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("/home/claude/work/BH_MASTER/00_START_HERE/tonight_results.png", dpi=110, facecolor="#fcfcfb")
