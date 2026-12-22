import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch

fig = plt.figure(figsize=(13, 16), dpi=110)
fig.patch.set_facecolor("white")
fig.text(0.5, 0.975, "HOW A MESSAGE CROSSES THE SWARM", ha="center", fontsize=26, weight="bold")
LAP, COMP = (0.5, 0.5), (2.5, 2.5)
R = 1.2

def panel(pos, n, title, phones, carry=None, arrows=(), note="", bad=None):
    ax = fig.add_axes(pos); ax.set_xlim(-0.2, 3.2); ax.set_ylim(-0.35, 3.2); ax.set_aspect("equal"); ax.axis("off")
    bg = FancyBboxPatch((-0.15, -0.3), 3.3, 3.45, boxstyle="round,pad=0,rounding_size=0.12", fc="#f6f9ff", ec="#99a", lw=1.5)
    ax.add_patch(bg)
    for c in (Circle(LAP, R, fc="#e8f0ff", ec="#5577cc", lw=1.2, ls="--", alpha=0.7),
              Circle(COMP, R, fc="#e9f7e9", ec="#3a9a3a", lw=1.2, ls="--", alpha=0.7)):
        ax.add_patch(c); c.set_clip_path(bg)
    ax.text(*LAP, "LAPTOP", ha="center", va="center", fontsize=12, weight="bold",
            bbox=dict(boxstyle="round", fc="#5577cc", ec="none"), color="white")
    ax.text(*COMP, "COMPUTER", ha="center", va="center", fontsize=12, weight="bold",
            bbox=dict(boxstyle="round", fc="#3a9a3a", ec="none"), color="white")
    for name, (x, y), col in phones:
        ax.add_patch(Circle((x, y), 0.13, fc=col, ec="#222", lw=1.5))
        ax.text(x, y - 0.25, name, ha="center", fontsize=11, weight="bold")
        if carry and name in carry:
            ax.text(x + 0.17, y + 0.1, "✉", fontsize=20, color="#d4a000" if carry[name] == "ok" else "#cc2222",
                    va="center")
    for (a, b, col, style) in arrows:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=22, lw=2.5, color=col,
                                     linestyle=style, shrinkA=14, shrinkB=14))
    ax.add_patch(Circle((0.05, 3.0), 0.16, fc="#1f4e9a", ec="none"))
    ax.text(0.05, 3.0, str(n), color="white", ha="center", va="center", fontsize=15, weight="bold")
    ax.text(0.3, 3.0, title, fontsize=14.5, weight="bold", va="center")
    ax.text(1.5, -0.16, note, ha="center", fontsize=11.5, color="#333")

G, Y, RD = "#7fd17f", "#ffd84d", "#ff7b7b"
panel([0.02, 0.66, 0.47, 0.29], 1, "Laptop shouts. Only phones in its circle hear.",
      [("Samsung1", (1.0, 1.1), G), ("Samsung2", (2.0, 0.6), G), ("RedMagic2", (0.7, 2.4), Y)],
      carry={"Samsung1": "ok"}, arrows=[(LAP, (1.0, 1.1), "#d4a000", "-")],
      note="2.8 km apart: the laptop and computer can't hear each other")
panel([0.51, 0.66, 0.47, 0.29], 2, "Nobody near? The phone KEEPS it and flies.",
      [("Samsung1", (1.75, 1.55), G), ("Samsung2", (2.7, 0.3), G), ("RedMagic2", (0.75, 2.35), Y)],
      carry={"Samsung1": "ok"}, arrows=[((1.0, 1.1), (1.75, 1.55), "#888", "--")],
      note="store - carry - forward (like a mail truck)")
panel([0.02, 0.35, 0.47, 0.29], 3, "Phone meets phone: it passes it on.",
      [("Samsung1", (1.45, 1.35), G), ("Samsung2", (2.05, 1.9), G), ("RedMagic2", (0.8, 2.3), Y)],
      carry={"Samsung1": "ok", "Samsung2": "ok"},
      arrows=[((1.45, 1.35), (2.05, 1.9), "#d4a000", "-"), ((2.05, 1.9), COMP, "#d4a000", "-")],
      note="in the computer's circle: delivered!")
panel([0.51, 0.35, 0.47, 0.29], 4, "The receipt flies back the same way.",
      [("Samsung1", (1.2, 1.0), G), ("Samsung2", (2.1, 2.0), G), ("RedMagic2", (0.8, 2.3), Y)],
      arrows=[(COMP, (2.1, 2.0), "#3a9a3a", "-"), ((2.1, 2.0), (1.2, 1.0), "#3a9a3a", "--"),
              ((1.2, 1.0), LAP, "#3a9a3a", "-")],
      note="phones that hear the receipt throw their copy away")

# liar row
ax = fig.add_axes([0.04, 0.17, 0.92, 0.16]); ax.set_xlim(0, 100); ax.set_ylim(0, 20); ax.axis("off")
ax.add_patch(FancyBboxPatch((0, 0), 100, 20, boxstyle="round,pad=0,rounding_size=1.5", fc="#fff3f3", ec="#c33", lw=2))
ax.text(2, 17, "A LIAR PHONE CAN'T CHANGE IT", fontsize=16, weight="bold", color="#c33")
ax.text(2, 12.8, 'Laptop writes:  "hello computer"   + a seal only the laptop and computer can make  ✔',
        fontsize=13)
ax.text(2, 8.8, 'Liar changes it:  "send all the oxygen to zone 9"   + the OLD seal  ✘  (it does not know the secret)',
        fontsize=13)
ax.text(2, 4.8, "Computer:  the seal doesn't match the words  ->  REFUSED.  The real copy still arrives through another phone.",
        fontsize=13, weight="bold")
ax.text(2, 1.3, "(the phones never need the secret: they only carry)", fontsize=11, color="#555")

# commands
ax = fig.add_axes([0.04, 0.015, 0.92, 0.14]); ax.set_xlim(0, 100); ax.set_ylim(0, 20); ax.axis("off")
ax.add_patch(FancyBboxPatch((0, 0), 100, 20, boxstyle="round,pad=0,rounding_size=1.5", fc="#f2f2f2", ec="#333", lw=2))
ax.text(2, 16.5, "On the laptop and the computer (same Wi-Fi as the phones, Python installed):", fontsize=14, weight="bold")
ax.text(4, 11.5, "LAPTOP:     python bh_phone_swarm.py sender Laptop", fontsize=14.5, family="monospace", color="#0a5",
        weight="bold")
ax.text(4, 7.0, "COMPUTER:   python bh_phone_swarm.py receiver Computer", fontsize=14.5, family="monospace",
        color="#0a5", weight="bold")
ax.text(2, 2.0, "Windows asks to allow Python on the network: tick PRIVATE, click Allow.  Then type on the laptop, press Enter.",
        fontsize=12.5)
fig.savefig("/home/claude/bh_swarm_phones/message_trip.png", facecolor="white")
print("ok")
