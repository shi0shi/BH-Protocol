#!/usr/bin/env python3
"""draw_audit.py - draws bhe_audit_results.png from the three results files (numbers are read, not typed)."""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BH, OTHER, INK, MUTED, GRID = "#2a78d6", "#a9a8a3", "#0b0b0b", "#52514e", "#e6e5e1"


def section(path, start, stop=None):
    txt = open(os.path.join(HERE, path)).read()
    a = txt.index(start)
    b = txt.index(stop, a + len(start)) if stop else len(txt)
    return txt[a:b]


def rows(block):
    out = {}
    for line in block.split("\n"):
        m = re.match(r"\s{2}(.+?)\s{2,}([\d.]+)\s+[+-][\d.]+%$", line)
        if m:
            out[m.group(1).strip()] = float(m.group(2))
    return out


def bars(ax, items, title, unit):
    names = [n for n, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    cols = [BH if n.startswith("BH") or n.startswith("5-bit") else OTHER for n in names]
    y = range(len(names))
    ax.barh(y, vals, color=cols, height=0.62, edgecolor="white", linewidth=2)
    for i, v in zip(y, vals):
        ax.text(v + max(vals) * 0.01, i, f"{v:.1f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y), names, fontsize=9, color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(unit, fontsize=9, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(vals) * 1.15)


def main():
    cmd = rows(section("bhe_fair_results.txt", "--- mix 'ops'", "--- mix 'switches'"))
    tel = rows(section("real_telemetry_results.txt", "--- sensor as 12-bit", "--- sensor as 16-bit"))
    pick_c = [("CBOR, flat sequence (schema knows the arity)", "CBOR (fair: shared schema)"),
              ("MessagePack, flat sequence", "MessagePack (fair)"),
              ("Protobuf (Google lib), one packed list", "Protobuf (Google library)"),
              ("plain byte varints (LEB128 + zigzag)", "plain byte varints"),
              ("BHE as written in v7 (exponent slot + envelopes)", "BHE as written in v7"),
              ("BHE + 5-bit varint slots (v5)", "BHE + number slots (v5)"),
              ("BHE option: one continuous slot stream (v5, no padding)", "BHE default (Nov 15): v5 stream"),
              ("5-bit slots, nothing else (no TILDE, no count; frame gives the length)", "5-bit slots, no grammar cost")]
    pick_t = [("CBOR, deltas (best of dense / sparse)", "CBOR deltas (fair)"),
              ("MessagePack, deltas (best of dense / sparse)", "MessagePack deltas (fair)"),
              ("Protobuf (Google lib), deltas (best of dense / sparse)", "Protobuf deltas (Google library)"),
              ("plain byte varints, deltas (best of dense / sparse)", "plain byte varints deltas"),
              ("deflate + shared dictionary, on CBOR deltas", "deflate + dictionary"),
              ("BHO Oct 2026 Uno sender (sparse only)", "BHO, Oct Uno code"),
              ("BHO Nov 15 Uno sender (empty + dense/sparse)", "BHO, Nov 15 Uno code")]
    rs = section("bhe_rs_results.txt", "=== Link: 1 flip per 100 bits ===", "=== Link: bursty")
    prot = []
    for key, label in [("Light + never-wrong", "Hamming + CRC + resend (old default)"),
                       ("RS-4 + CRC-16 + resend", "RS-4 + CRC + resend (new default)"),
                       ("RS-6 + CRC-16 + resend", "RS-6 + CRC + resend"),
                       ("never-wrong: CRC-16 + counter, resend", "CRC + resend only"),
                       ("Profile Maximum as written", "Profile Maximum as written (no resend)")]:
        line = next(l for l in rs.split("\n") if l.startswith(key))
        nums = re.findall(r"[\d.]+%?", line[66:])
        prot.append((label, float(nums[1]), int(nums[2]), nums[3]))

    fig = plt.figure(figsize=(11, 11.5), facecolor="#fcfcfb")
    gs = fig.add_gridspec(3, 1, height_ratios=[8, 7, 5], hspace=0.55, left=0.33, right=0.95, top=0.895, bottom=0.05)
    fig.suptitle("BH audit, Nov 15 2026: fair size tests (incl. real NASA data) + Reed-Solomon", x=0.03, ha="left",
                 fontsize=14, fontweight="bold", color=INK)
    fig.text(0.03, 0.94, "Top two charts: blue = BH, grey = other formats given the same shared schema. Shorter bar = smaller.",
             fontsize=9.5, color=MUTED)
    bars(fig.add_subplot(gs[0]), [(b, cmd[a]) for a, b in pick_c],
         "Commands ('ops' mix), body bytes per packet", "bytes per packet (smaller is better)")
    bars(fig.add_subplot(gs[1]), [(b, tel[a]) for a, b in pick_t],
         "REAL NASA SMAP telemetry (67,592 packets, 12-bit), body bytes per packet", "bytes per packet (smaller is better)")
    ax = fig.add_subplot(gs[2])
    names = [p[0] for p in prot][::-1]
    vals = [p[1] for p in prot][::-1]
    ax.barh(range(len(names)), vals, color=[BH if "RS" in n else OTHER for n in names], height=0.62,
            edgecolor="white", linewidth=2)
    for i, p in enumerate(prot[::-1]):
        ax.text(p[1] + 0.6, i, f"{p[1]:.1f} B   wrong {p[2]}, lost {p[3]}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(names)), names, fontsize=9, color=INK)
    ax.set_title("Noisy link (1 flip/100 bits, 5% lost); blue = Reed-Solomon",
                 loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel("bytes sent per command (smaller is better)", fontsize=9, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(vals) * 1.6)
    out = os.path.join(HERE, "bhe_audit_results.png")
    fig.savefig(out, dpi=130, facecolor=fig.get_facecolor())
    print(out)


if __name__ == "__main__":
    main()
