#!/usr/bin/env python3
"""
core_vs_flat_test.py - does the information-gravity layout (core + changes) earn its keep?

Same moon-base panel telemetry as bho_chip/make_stream.py (7 channels, 600 updates = 60 s at 10/s),
same BH 5-bit slot packing, same 2-byte header + CRC-16 on every packet. Only the LAYOUT changes.

LAYOUTS  (every "+ seq" layout gets the same tools: sequence numbers, and a reading turns grey the
          moment its packet is missed; it turns live again only when the screen can PROVE it is right)
  A. Flat + seq            every packet carries every channel's full value. Heals on the next packet.
  D. Send-on-change + seq  changed channels sent as full values. After a loss, each channel stays grey
                           until that channel's own next value arrives.
  C. Changes only + seq    one core at the start, then only changes. After a loss: grey for good.
  E. Core + changes + seq  BHO as built: core (keyframe) every 20 packets, changes in between.
  F. E + ask               same, but the screen asks for a core right away (back channel).
  Naive references (no seq, no grey, the screen just shows whatever it has):
  B. Changes only, naive
  D0. Send-on-change, naive (the usual industry way)

SCORE, every channel, every update (0.1 s):
  right   shown live and exactly correct
  grey    screen knows it might be stale and shows it grey
  WRONG   shown live but wrong (the dangerous one)

PREDICTION (from the gravity model) - written BEFORE running, so it can fail:
  P1. On the structured panel data, E is at least 2x smaller than A and still 0 WRONG.
  P2. Naive layouts with no core (B, D0) show WRONG values once packets are lost.
  P3. On pure noise data (every value random each update), core + changes saves nothing:
      E is NOT smaller than A by more than 10%. "You can't compress noise."
  P4. With a back channel, the core layout (F) keeps nearly all of flat's right-%:
      within 5 points of A at 10% loss, while staying at least 2x smaller.
If any of P1-P4 fails, the gravity layout is not doing what the theory says.
"""
import binascii
import struct
import sys
from pathlib import Path

import numpy as np

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if SRC is None:
    sys.exit("usage: core_vs_flat_test.py <path to bho_chip folder>")
sys.path.insert(0, str(SRC))
from make_stream import CHANNELS, Slots, telemetry, zz  # noqa: E402  (Shio's own sender code)

NCH = len(CHANNELS)
KEY_EVERY = 20


def wrap(body_nodes: bytes, key: bool, seq: int) -> int:
    """Size in bytes of one packet: 2-byte header + body + CRC-16 (same as BHO)."""
    head = bytes([(0x80 if key else 0) | (seq & 127), len(body_nodes) // 2])
    pkt = head + body_nodes
    return len(pkt + struct.pack(">H", binascii.crc_hqx(pkt, 0xFFFF)))


def predictor(c, last, prev):
    if CHANNELS[c][2] == 1 and prev is not None:   # clock: linear guess
        return 2 * last[c] - prev[c]
    return last[c]


# ---------------------------------------------------------------------------
# Encoders: return (sizes per packet, what each packet carries)
# ---------------------------------------------------------------------------
def enc_flat(vals):
    sizes, msgs = [], []
    for t, v in enumerate(vals):
        s = Slots()
        for x in v:
            s.ue(zz(int(x)))
        sizes.append(wrap(s.nodes(), True, t))
        msgs.append(("full", list(map(int, v))))
    return sizes, msgs


def enc_changes(vals, key_every=None, ask_at_fn=None):
    """Core + changes (prediction residuals). key_every=None -> only one core at t=0."""
    sizes, msgs = [], []
    last = prev = None
    for t, v in enumerate(vals):
        v = list(map(int, v))
        key = last is None or (key_every and t % key_every == 0) or (ask_at_fn and ask_at_fn(t))
        s = Slots()
        if key:
            for x in v:
                s.ue(zz(x))
            msgs.append(("full", v))
            prev = list(v)
        else:
            idx, res = 0, []
            for c, x in enumerate(v):
                r = x - predictor(c, last, prev)
                res.append(r)
                if r:
                    s.ue(c - idx)
                    s.ue(zz(r))
                    idx = c + 1
            s.ue(NCH - idx)
            msgs.append(("delta", res))
            prev = list(last)
        last = v
        sizes.append(wrap(s.nodes(), key, t))
    return sizes, msgs


def enc_send_on_change(vals):
    sizes, msgs = [], []
    last = None
    for t, v in enumerate(vals):
        v = list(map(int, v))
        s = Slots()
        if last is None:
            ch = {c: x for c, x in enumerate(v)}
        else:
            ch = {c: x for c, x in enumerate(v) if x != last[c]}
        idx = 0
        for c in sorted(ch):
            s.ue(c - idx)
            s.ue(zz(ch[c]))
            idx = c + 1
        s.ue(NCH - idx)
        sizes.append(wrap(s.nodes(), last is None, t))
        msgs.append(("abs", ch))
        last = v
    return sizes, msgs


# ---------------------------------------------------------------------------
# Receivers: replay what arrived, score every channel every tick
# ---------------------------------------------------------------------------
def score(vals, lost, layout, msgs):
    """layout: 'A','D','C','E','F' use seq + grey; 'B','D0' are naive."""
    seq = layout in ("A", "D", "C", "E", "F")
    right = grey = wrong = 0
    shown = None
    live = [False] * NCH
    last = prev = None
    for t, v in enumerate(vals):
        v = list(map(int, v))
        if lost[t]:
            if seq:
                live = [False] * NCH      # missed packet: every reading might be stale now
        else:
            kind, data = msgs[t]
            if kind == "full":
                shown = list(data)
                live = [True] * NCH
                prev, last = list(data), list(data)
            elif kind == "delta":
                if seq and not all(live):
                    pass                  # changes on top of broken memory: refuse, stay grey
                elif last is not None:
                    new = [predictor(c, last, prev) + data[c] for c in range(NCH)]
                    prev, last = last, new
                    shown = list(new)
            elif kind == "abs":
                if shown is None:
                    shown = [0] * NCH
                for c, x in data.items():
                    shown[c] = x
                    live[c] = True        # this channel's own fresh value: proven right again
                # channels not in the packet: unchanged since the last packet. That proves them right
                # only if they were already live (no loss since their last value).
        for c in range(NCH):
            if shown is None or (seq and not live[c]):
                grey += 1
            elif shown[c] == v[c]:
                right += 1
            else:
                wrong += 1
    n = len(vals) * NCH
    return 100 * right / n, 100 * grey / n, 100 * wrong / n


def run_layouts(vals, lost):
    out = {}
    s, m = enc_flat(vals)
    out["A"] = (np.mean(s), *score(vals, lost, "A", m))
    s, m = enc_changes(vals, key_every=None)
    out["B"] = (np.mean(s), *score(vals, lost, "B", m))
    out["C"] = (np.mean(s), *score(vals, lost, "C", m))
    s, m = enc_send_on_change(vals)
    out["D"] = (np.mean(s), *score(vals, lost, "D", m))
    out["D0"] = (np.mean(s), *score(vals, lost, "D0", m))
    s, m = enc_changes(vals, key_every=KEY_EVERY)
    out["E"] = (np.mean(s), *score(vals, lost, "E", m))
    # F: screen notices a loss when the next packet arrives and asks; the core comes one tick later
    ask = set()
    for t in range(len(vals)):
        if lost[t]:
            ask.add(t + 2)
    s, m = enc_changes(vals, key_every=KEY_EVERY, ask_at_fn=lambda t: t in ask)
    out["F"] = (np.mean(s), *score(vals, lost, "F", m))
    return out


def noise_data(n=600, seed=4):
    """Same 7 channels, but every value is random every update (no core, no pattern)."""
    rng = np.random.default_rng(seed)
    cols = []
    for _name, _dec, _pred, _lo, _hi, bmin, bmax in CHANNELS[:6]:
        cols.append(rng.integers(bmin, bmax + 1, n))
    cols.append(rng.integers(0, 10 ** 4, n))   # clock replaced by noise too
    return np.stack(cols, 1)


NAMES = {
    "A": "Flat + seq",
    "D": "Send-on-change + seq",
    "C": "Changes only + seq (no core)",
    "E": "Core + changes + seq (BHO)",
    "F": "Core + changes + seq + ask",
    "B": "naive: changes only",
    "D0": "naive: send-on-change (industry)",
}


def table(title, vals, loss, seeds):
    rows = {k: [] for k in NAMES}
    for sd in seeds:
        lost = np.random.default_rng(1000 + sd).random(len(vals)) < loss
        lost[0] = False                      # everyone gets the first packet
        for k, r in run_layouts(vals, lost).items():
            rows[k].append(r)
    lines = [f"\n{title}  |  {int(loss * 100)}% packets lost  |  {len(seeds)} runs averaged",
             f"{'Layout':40s} {'B/update':>9s} {'right %':>8s} {'grey %':>8s} {'WRONG %':>8s}"]
    res = {}
    for k, name in NAMES.items():
        a = np.mean(rows[k], 0)
        res[k] = a
        lines.append(f"{k+".":3s} {name:36s} {a[0]:9.1f} {a[1]:8.1f} {a[2]:8.1f} {a[3]:8.2f}")
    return "\n".join(lines), res


def main():
    seeds = range(20)
    panel = telemetry()
    noise = noise_data()
    out = [__doc__.strip().split("PREDICTION")[0].strip(), ""]
    out.append("PREDICTION" + __doc__.split("PREDICTION")[1].rstrip())
    results = {}
    for loss in (0.0, 0.05, 0.10, 0.20):
        txt, r = table("STRUCTURED: moon-base panel (simulated telemetry)", panel, loss, seeds)
        out.append(txt)
        results[("panel", loss)] = r
    for loss in (0.0, 0.10):
        txt, r = table("NOISE: every value random every update", noise, loss, seeds)
        out.append(txt)
        results[("noise", loss)] = r

    p = results[("panel", 0.10)]
    q = results[("noise", 0.0)]
    p1 = p["A"][0] / p["E"][0] >= 2 and p["E"][3] == 0
    p2 = p["B"][3] > 0 and p["D0"][3] > 0
    p4 = (p["A"][1] - p["F"][1]) <= 5 and p["A"][0] / p["F"][0] >= 2
    p3 = q["E"][0] >= 0.9 * q["A"][0]
    out.append("\nVERDICT")
    out.append(f"P1 core+changes >= 2x smaller than flat AND 0 wrong (panel, 10% loss): "
               f"{'PASS' if p1 else 'FAIL'}  (flat {p['A'][0]:.1f} B vs core {p['E'][0]:.1f} B = "
               f"{p['A'][0] / p['E'][0]:.2f}x; wrong {p['E'][3]:.2f}%)")
    out.append(f"P2 no-core layouts show wrong values after loss: {'PASS' if p2 else 'FAIL'}  "
               f"(B wrong {p['B'][3]:.1f}%, D0 wrong {p['D0'][3]:.1f}%)")
    out.append(f"P4 with ask, core keeps flat's right-% within 5 points, >= 2x smaller: "
               f"{'PASS' if p4 else 'FAIL'}  (right: flat {p['A'][1]:.1f}% vs F {p['F'][1]:.1f}%; "
               f"size {p['A'][0] / p['F'][0]:.2f}x smaller)")
    out.append(f"P3 on noise, core+changes saves nothing (within 10% of flat): {'PASS' if p3 else 'FAIL'}  "
               f"(flat {q['A'][0]:.1f} B vs core {q['E'][0]:.1f} B)")
    text = "\n".join(out)
    print(text)
    Path("core_vs_flat_results.txt").write_text(text + "\n")
    np.save("core_vs_flat_results.npy", {str(k): v for k, v in results.items()}, allow_pickle=True)


if __name__ == "__main__":
    main()
