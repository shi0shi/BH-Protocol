import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

fig = plt.figure(figsize=(13, 15), dpi=110)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 130); ax.set_ylim(0, 150); ax.axis("off")
fig.patch.set_facecolor("white")

def box(x, y, w, h, fc, ec="#333", lw=2, r=1.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))

def step(n, y, title):
    ax.add_patch(Circle((5, y), 3, fc="#1f4e9a", ec="none"))
    ax.text(5, y, str(n), color="white", ha="center", va="center", fontsize=20, weight="bold")
    ax.text(10, y, title, fontsize=19, weight="bold", va="center")

ax.text(65, 146, "BH PHONE SWARM - SETUP", ha="center", fontsize=26, weight="bold")

# step 1: install
step(1, 138, "On EVERY phone: get Termux (F-Droid or GitHub, NOT Play Store)")
box(10, 122, 112, 11, "#f2f2f2")
ax.text(13, 130, "Open Termux and type (press Enter after each line, answer  y  if asked):", fontsize=14)
ax.text(13, 125, "pkg update        pkg install python", fontsize=17, family="monospace", weight="bold", color="#0a5")

# step 2: get the file
step(2, 115, "Put the file on each phone")
box(10, 97, 112, 13, "#f2f2f2")
ax.text(13, 106, "Download bh_phone_swarm.py on the phone (it lands in Downloads). Then in Termux:", fontsize=14)
ax.text(13, 101, "termux-setup-storage        cp ~/storage/downloads/bh_phone_swarm.py .", fontsize=15,
        family="monospace", weight="bold", color="#0a5")
ax.text(13, 98, "", fontsize=1)
ax.text(30.5, 97.6, "(tap Allow)", fontsize=12, color="#555")

# step 3: one wi-fi
step(3, 90, "Same Wi-Fi for all 4 (or turn on Hotspot on one phone, the others join it)")
ax.add_patch(Circle((65, 79), 4.5, fc="#ffd84d", ec="#333", lw=2))
ax.text(65, 79, "Wi-Fi", ha="center", va="center", fontsize=13, weight="bold")
for r in (6.5, 8.5):
    ax.add_patch(Circle((65, 79), r, fc="none", ec="#e0a800", lw=1.5, ls="--"))

# step 4: the four phones
phones = [(12, "RedMagic1", "GAS STATION", "station", "#d9ecff"),
          (40, "Samsung1", "COMMUTER", "commuter", "#e3f6e3"),
          (68, "Samsung2", "COMMUTER", "commuter", "#e3f6e3"),
          (96, "RedMagic2", "IDLER", "idler", "#fff0d9")]
step(4, 69.5, "On each phone type ONE line:  python bh_phone_swarm.py  <job>  <name>")
for x, name, role, cmd, col in phones:
    box(x, 30, 24, 34, col, r=3)
    ax.add_patch(Rectangle((x + 2, 34), 20, 23, fc="#111", ec="none"))
    ax.text(x + 12, 60.5, name, ha="center", fontsize=14, weight="bold")
    ax.text(x + 12, 31.5, role, ha="center", fontsize=12, weight="bold", color="#1f4e9a")
    ax.text(x + 3, 54, "python bh_phone_", color="#3f3", family="monospace", fontsize=10)
    ax.text(x + 3, 50.5, "swarm.py " + cmd, color="#3f3", family="monospace", fontsize=10, weight="bold")
    ax.text(x + 3, 47, name, color="#3f3", family="monospace", fontsize=10, weight="bold")
    ax.text(x + 3, 41, "(one line)", color="#999", fontsize=9)
    pass

# tips
box(4, 2, 122, 25, "#fff7f7", ec="#c33")
ax.text(7, 23, "TIPS", fontsize=16, weight="bold", color="#c33")
tips = ["Keep the screens ON (pull down Termux's notification -> 'Acquire wakelock'). Sleeping phones drop the shouts.",
        "Nobody says 'met ...' after 30 s?  Each phone prints  'My address: 192.168.x.x'.  Add the OTHER three:",
        "    python bh_phone_swarm.py commuter Samsung1 --peers 192.168.43.1,192.168.43.20,192.168.43.31",
        "Try a liar: add  --liar  to one phone. Watch the gas station BAN it.  Outsider:  --key oops  (everyone ignores it).",
        "Stop: Ctrl+C (Termux keyboard: CTRL key, then c). It prints how many answers were wrong (should be 0)."]
for i, t in enumerate(tips):
    ax.text(7, 18.5 - i * 3.6, t, fontsize=12.5, family="monospace" if t.startswith("    ") else None)
fig.savefig("/home/claude/bh_swarm_phones/phone_setup.png", facecolor="white")
print("ok")
