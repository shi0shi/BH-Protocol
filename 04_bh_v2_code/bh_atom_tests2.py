#!/usr/bin/env python3
"""bh_atom_tests2.py - BH Atom follow-ups (job 5) + Shio's two layers of protection (rule A9). Oct 21 evening.

PREDICTIONS (written before running):
T4. MODE MAP ONLY WHEN IT CHANGES (fix for T2-H). The full map is sent only in a core packet where a mode changed;
    every core packet carries a 3-bit map version in spare header bits (no extra bytes). A receiver whose version
    doesn't match stays grey and asks. Moon-base panel, 10% loss, 20 runs.
    T4a  on the clean panel H2 is no bigger than G (+0.02 B/update at most)       (T2-H failed by 0.1 B)
    T4b  on the panel with noisy bursts, H2 is smaller than H (map sent every core packet)
    T4c  0 wrong everywhere
T5. CRYSTALS (rule D4): a pattern that repeats long enough becomes a library entry. A day cycle (period 60 ticks)
    plus small noise; once 3 cycles in a row match within the promise, the average cycle is sent ONCE as a crystal
    (library entry with a hash), then each reading = "crystal value + small fix". Rule B3: only if it pays.
    T5a  periodic data: crystal saves at least 30% over changes-from-core (G), including the crystal's own cost
    T5b  non-periodic data (random walk): no crystal forms (rule B3 refuses), so it costs at most +1%
    T5c  0 wrong; a receiver that missed the crystal stays grey and asks (no wrong values)
T6. LONGEST CHAIN (rule C4, data for Shio's call). Picture strips (64 rows) where each strip leans on the one
    above (declared link), but the chain restarts every L strips. 10% of strips lost, the 5 test pictures, exact.
    Prediction: bytes shrink as L grows but most of the saving is already there at L = 4; grey grows with L.
T7. TWO LAYERS OF PROTECTION (rule A9). Molecules = 1 core packet then change packets (field nodes), sent over a link
    with 10% lost packets AND flipped bits (1 in 1,000, plus bursts). Four designs:
      V0 nothing                V1 layer 1 only: every node in Hamming SEC-DED (the belt)
      V2 layer 2 only: the electric field = CRC-16 per packet + counter + core tag on change packets
      V3 both layers
    T7a  V0 and V1 show wrong values (the belt alone can't see a field attached to the wrong core)
    T7b  V2 and V3 show 0 wrong
    T7c  V3 greys less than V2 (the belt fixes single flips, so fewer packets fail the field check)
    T7d  molecule bigger than one packet: an electric field per PACKET (each with the core tag) greys less than one
         field around the whole molecule, and both show 0 wrong
Run: python bh_atom_tests2.py   -> bh_atom_tests2_results.txt
"""
import binascii
import hashlib
import os
import struct
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BHO = os.path.join(HERE, "..", "02_prototypes_and_tests", "bho_chip")
sys.path.insert(0, HERE)
sys.path.insert(0, BHO)
import bhcore as B                                        # noqa: E402
from make_stream import CHANNELS, Slots, telemetry, zz    # noqa: E402

OUT = []
NCH = len(CHANNELS)
KEY = 20


def say(s=""):
    print(s, flush=True); OUT.append(s)


def verdict(name, ok, detail):
    say(f"  {name}: {'PASS' if ok else 'FAIL'}  ({detail})")
    return ok


def wrap(body, key, seq):
    head = bytes([(0x80 if key else 0) | (seq & 127), len(body) // 2])
    pkt = head + body
    return len(pkt + struct.pack(">H", binascii.crc_hqx(pkt, 0xFFFF)))


def slot_bits(v):
    return 5 if zz(v) < 31 else 5 + 5 * max(1, -(-(zz(v) - 31).bit_length() // 4))


def core_pred(core, slope, c, dt):
    return core[c] + (slope[c] * dt if CHANNELS[c][2] == 1 else 0)


# =============================================================================== T4
def run_layout(vals, lost, layout):
    """G (changes from core), H (map in every core packet), H2 (map only when it changes, version in spare bits)."""
    n = len(vals); sizes = []
    core = slope = None; core_t = -10 ** 9; core_seq = -1
    modes = [1] * NCH; temp = [5.0] * NCH
    sent_modes = None; ver = 0; force_map = True
    ask_at = set()
    r_core = r_slope = None; r_core_seq = -2; r_modes = [1] * NCH; r_ver = None; shown = None; live = False
    right = grey = wrong = 0
    prev_v = None
    for t in range(n):
        v = [int(x) for x in vals[t]]
        key = core is None or t - core_t >= KEY or t in ask_at
        s = Slots()
        if key:
            if layout in ("H", "H2"):
                modes = [1 if temp[c] < slot_bits(v[c]) else 0 for c in range(NCH)]
            core = list(v); slope = [v[c] - prev_v[c] if prev_v else 0 for c in range(NCH)]
            core_t = t; core_seq = t
            for c in range(NCH):
                s.ue(zz(core[c]))
                if CHANNELS[c][2] == 1:
                    s.ue(zz(slope[c]))
            with_map = False
            if layout == "H":
                with_map = True
            elif layout == "H2":
                if sent_modes != modes or force_map or t in ask_at:
                    if sent_modes is not None and sent_modes != modes:
                        ver = (ver + 1) & 7
                    sent_modes = list(modes); with_map = True; force_map = False
            if with_map:
                mm = sum(m << i for i, m in enumerate(modes))
                s.ue(mm & 31); s.ue(mm >> 5)
            body = s.nodes()
            assert len(body) // 2 < 32       # the version rides in the 3 spare bits of the length byte
            size = wrap(body, True, t)
            msg = ("core", list(core), list(slope), list(modes) if with_map else None, t, ver)
        else:
            body = []
            for c in range(NCH):
                r = v[c] - core_pred(core, slope, c, t - core_t)
                if modes[c]:
                    s.ue(zz(r)); body.append(r)
                else:
                    s.ue(zz(v[c])); body.append(v[c])
            size = wrap(s.nodes(), False, t) + 1
            msg = ("chg", body, core_seq)
        for c in range(NCH):
            r = v[c] - core_pred(core, slope, c, t - core_t) if not key else 0
            temp[c] = 0.9 * temp[c] + 0.1 * slot_bits(r)
        sizes.append(size); prev_v = v
        if lost[t]:
            live = False
            if msg[0] == "core":
                ask_at.add(t + 2)
        else:
            if msg[0] == "core":
                _, r_core, r_slope, md, r_core_seq, mv = msg
                if layout == "G":
                    r_modes = [1] * NCH; ok = True
                elif md is not None:
                    r_modes = list(md); r_ver = mv; ok = True
                else:
                    ok = (r_ver == mv)            # H2: same version as the map I hold?
                    if not ok:
                        ask_at.add(t + 2)         # missed a map change: ask; stay grey till a map arrives
                if ok:
                    shown = list(r_core); live = True; r_ct = t
                else:
                    live = False; r_core = None
            else:
                _, body, ref = msg
                if ref != r_core_seq or r_core is None:
                    live = False
                else:
                    shown = [body[c] + (core_pred(r_core, r_slope, c, t - r_ct) if r_modes[c] else 0) for c in range(NCH)]
                    live = True
        for c in range(NCH):
            if not live or shown is None:
                grey += 1
            elif shown[c] == v[c]:
                right += 1
            else:
                wrong += 1
    tot = n * NCH
    return np.mean(sizes), 100 * right / tot, 100 * grey / tot, 100 * wrong / tot


def t4():
    say("\nT4. Mode map only when it changes (fix for T2-H); moon-base panel, 10% loss, 20 runs")
    panel = telemetry()
    rng = np.random.default_rng(7)
    mixed = panel.copy()
    for c in (1, 5):
        t = 0
        while t < len(mixed):
            t += int(rng.integers(30, 90)); L = int(rng.integers(20, 40))
            mixed[t:t + L, c] = mixed[t:t + L, c] + rng.integers(-400, 400, len(mixed[t:t + L]))
            t += L
    res = {}
    for dname, vals in (("panel", panel), ("panel with noisy bursts", mixed)):
        rows = {k: [] for k in ("G changes-from-core", "H map in every core packet", "H2 map only on change")}
        for sd in range(20):
            lost = np.random.default_rng(1000 + sd).random(len(vals)) < 0.10; lost[0] = False
            rows["G changes-from-core"].append(run_layout(vals, lost, "G"))
            rows["H map in every core packet"].append(run_layout(vals, lost, "H"))
            rows["H2 map only on change"].append(run_layout(vals, lost, "H2"))
        say(f"  {dname}:   {'layout':30s} {'B/update':>9s} {'right %':>8s} {'grey %':>7s} {'WRONG %':>8s}")
        for k, r in rows.items():
            m = np.mean(r, 0); res[(dname, k)] = m
            say(f"  {'':{len(dname) + 4}s}{k:30s} {m[0]:9.3f} {m[1]:8.1f} {m[2]:7.1f} {m[3]:8.2f}")
    G_, H_, H2 = (res[("panel", k)] for k in ("G changes-from-core", "H map in every core packet", "H2 map only on change"))
    verdict("T4a clean panel: H2 no bigger than G (+0.02 B)", H2[0] <= G_[0] + 0.02, f"H2 {H2[0]:.3f} vs G {G_[0]:.3f} (H {H_[0]:.3f})")
    Hm, H2m = res[("panel with noisy bursts", "H map in every core packet")], res[("panel with noisy bursts", "H2 map only on change")]
    verdict("T4b noisy bursts: H2 smaller than H", H2m[0] < Hm[0], f"H2 {H2m[0]:.3f} vs H {Hm[0]:.3f}")
    wr = max(v[3] for v in res.values())
    verdict("T4c 0 wrong", wr == 0, f"worst {wr:.2f}%")


# =============================================================================== T5
def t5():
    say("\nT5. Crystals (rule D4): a repeating pattern becomes a library entry; 10% loss, 20 runs")
    P, NT = 60, 1800
    def periodic(seed):
        r = np.random.default_rng(seed)
        base = (800 * np.sin(2 * np.pi * np.arange(P) / P) + 300 * np.sin(6 * np.pi * np.arange(P) / P)).astype(int)
        base += r.integers(-50, 50, P)                              # an irregular shape (an airlock / day cycle)
        return np.array([base[t % P] + int(r.integers(-2, 3)) for t in range(NT)])
    def walk(seed):
        r = np.random.default_rng(seed)
        return np.cumsum(r.integers(-30, 31, NT))
    X = 3   # promise: never off by more than 3

    def run(vals, lost, use_crystal):
        """Single channel. G: core every KEY ticks, changes from core (promise X: steps of 2X+1).
        Crystal: when the last 3 cycles all matched within X of each other, the sender proposes a crystal (the average
        cycle, sent once in pieces of a core packet), the receiver keeps it with its hash; from then on every reading is
        'phase + fix' relative to the crystal. Kept only if it paid over the last cycle (rule B3)."""
        step = 2 * X + 1
        bits = 0; right = grey = wrong = 0
        core = None; core_t = -10 ** 9; ask = set()
        crystal = None; cr_hash = None; r_crystal = None; r_hash = None; crystal_on = False
        r_core = None; r_core_t = None
        hist = []
        cost_g = cost_c = 0.0
        for t in range(len(vals)):
            v = int(vals[t]); hist.append(v)
            # sender: maybe form a crystal (rule D4 + B3)
            if use_crystal and crystal is None and t >= 3 * P and t % P == 0:
                cyc = np.array(hist[-3 * P:]).reshape(3, P)
                if (cyc.max(0) - cyc.min(0)).max() <= 2 * X:
                    crystal = np.round(cyc.mean(0)).astype(int); cr_hash = hashlib.sha256(crystal.tobytes()).digest()[:4]
                    crystal_on = True
                    pk = 8 * (2 + 4 + 2) + sum(slot_bits(int(x)) for x in crystal)     # header, hash, CRC + values
                    bits += pk
                    if not lost[t]:
                        r_crystal, r_hash = crystal, cr_hash
            if crystal_on:
                pred = int(crystal[t % P])
                q = (v - pred + X) // step if v >= pred else -((pred - v + X) // step)
                b = 8 * 5 + slot_bits(q)          # header + hash tag (crystal named by its hash) + CRC
                bits += b; cost_c += b
                r = pred + q * step
                if lost[t]:
                    grey += 1; continue
                if r_crystal is None or r_hash != cr_hash:
                    grey += 1; ask.add(t)         # missed the crystal: ask for it (one round trip)
                    if t + 1 < len(vals):
                        r_crystal, r_hash = crystal, cr_hash; bits += 8 * 8 + sum(slot_bits(int(x)) for x in crystal)
                    continue
                shown = int(r_crystal[t % P]) + q * step
            else:
                key = core is None or t - core_t >= KEY or t in ask
                if key:
                    core = v; core_t = t; slope = v - hist[-2] if len(hist) > 1 else 0
                    b = 8 * 4 + slot_bits(v) + slot_bits(slope); r = v
                    bits += b
                    if lost[t]:
                        grey += 1; ask.add(t + 2); continue
                    r_core, r_core_t, r_slope = core, t, slope; shown = v
                else:
                    pg = core + slope * (t - core_t)          # linear guess from the core
                    q = (v - pg + X) // step if v >= pg else -((pg - v + X) // step)
                    b = 8 * 5 + slot_bits(q); bits += b
                    if lost[t] or r_core is None or r_core_t != core_t:
                        grey += 1; continue
                    shown = r_core + r_slope * (t - r_core_t) + q * step
            if abs(shown - v) <= X:
                right += 1
            else:
                wrong += 1
        n = len(vals)
        return bits / 8 / n, 100 * right / n, 100 * grey / n, 100 * wrong / n

    res = {}
    for dname, gen in (("periodic (day cycle)", periodic), ("random walk", walk)):
        g, c = [], []
        for sd in range(20):
            vals = gen(sd)
            lost = np.random.default_rng(500 + sd).random(len(vals)) < 0.10; lost[0] = False
            g.append(run(vals, lost, False)); c.append(run(vals, lost, True))
        res[dname] = (np.mean(g, 0), np.mean(c, 0))
        say(f"  {dname:22s} G: {res[dname][0][0]:.2f} B/reading, right {res[dname][0][1]:.1f}%, wrong {res[dname][0][3]:.2f}% | "
            f"with crystals: {res[dname][1][0]:.2f} B/reading, right {res[dname][1][1]:.1f}%, wrong {res[dname][1][3]:.2f}%")
    gp, cp = res["periodic (day cycle)"]; gw, cw = res["random walk"]
    say("    (every packet here carries 5 bytes of header + tag + check for ONE reading, so the packet cost hides most of "
        "the gain; with many readings per packet the crystal's share grows)")
    verdict("T5a periodic: crystal saves >= 30%", cp[0] <= 0.7 * gp[0], f"{100 * (1 - cp[0] / gp[0]):.0f}% saved")
    verdict("T5b random walk: costs at most +1%", cw[0] <= 1.01 * gw[0], f"{100 * (cw[0] / gw[0] - 1):+.1f}%")
    verdict("T5c 0 wrong", max(gp[3], cp[3], gw[3], cw[3]) == 0, "all four")


# =============================================================================== T6
def t6():
    say("\nT6. Longest chain of declared links (rule C4, data for Shio's call): strips of 64 rows, exact,")
    say("    each strip leans on the one above, chain restarts every L strips; 10% of strips lost (expected values)")
    tdir = os.path.join(HERE, "..", "testimgs")
    pics = []
    for n, sub in (("cat", 1), ("coffee", 1), ("astronaut", 1), ("carpet", 2), ("room", 2)):
        pics.append(np.ascontiguousarray(np.array(Image.open(os.path.join(tdir, n + ".png")).convert("RGB"))[::sub, ::sub]))
    rows = []
    linked = B.F_BOND | B.F_CARRY_STATE | B.F_CARRY_ROW
    for L in (1, 2, 3, 4, 6, 8, 16, 1000):
        tot = 0; grey_px = 0.0; npx = 0
        for img in pics:
            h = img.shape[0]; ns = -(-h // 64)
            for g0 in range(0, ns, L):
                part = img[g0 * 64:min(h, (g0 + L) * 64)]
                st, rec = B.pixel_encode(part, 0, linked if L > 1 else B.F_BOND, strip_rows=64)
                tot += sum(map(len, st))
                k = len(st)
                # strip j of the chain is shown only if strips 0..j all arrived: P = 0.9^(j+1)
                rows_in = [min(64, part.shape[0] - 64 * j) for j in range(k)]
                grey_px += sum(r * (1 - 0.9 ** (j + 1)) for j, r in enumerate(rows_in)) * img.shape[1]
            npx += img.shape[0] * img.shape[1]
        rows.append((L, tot, 100 * grey_px / npx))
    base = rows[0][1]
    say(f"    {'chain L':>8s} {'bytes':>10s} {'vs L=1':>8s} {'grey %':>7s}")
    for L, tot, gp in rows:
        say(f"    {('no limit' if L >= 1000 else str(L)):>8s} {tot:10,d} {100 * (tot / base - 1):+7.2f}% {gp:7.1f}")
    full = rows[0][1] - rows[-1][1]
    at4 = rows[0][1] - [r for r in rows if r[0] == 4][0][1]
    verdict("T6 most of the saving is there at L = 4", full > 0 and at4 >= 0.5 * full,
            f"L=4 gets {100 * at4 / max(full, 1):.0f}% of the full saving; grey {rows[0][2]:.1f}% at L=1 -> "
            f"{[r for r in rows if r[0] == 4][0][2]:.1f}% at L=4 -> {rows[-1][2]:.1f}% unlimited")


# =============================================================================== T7
DATA_POS = [p for p in range(1, 22) if p & (p - 1)]
PMASK = [sum(1 << p for p in range(1, 22) if p & (1 << i)) for i in range(5)]


def ham_enc(d):
    cw = 0
    for i, p in enumerate(DATA_POS):
        cw |= ((d >> i) & 1) << p
    for i in range(5):
        cw |= (bin(cw & PMASK[i]).count("1") & 1) << (1 << i)
    return cw | (bin(cw).count("1") & 1)


def ham_dec(cw):
    """-> (data, status) status 0 ok, 1 fixed, 2 detected (can't fix)."""
    syn = 0
    for i in range(5):
        if bin(cw & PMASK[i]).count("1") & 1:
            syn |= 1 << i
    par = bin(cw).count("1") & 1
    st = 0
    if syn and par:
        if syn < 22:
            cw ^= 1 << syn
        st = 1
    elif syn and not par:
        st = 2
    elif par:
        st = 1
    d = 0
    for i, p in enumerate(DATA_POS):
        d |= ((cw >> p) & 1) << i
    return d, st


def t7():
    say("\nT7. Two layers of protection (rule A9): 10% packets lost + flipped bits (1 in 1,000 + bursts), 4,000 ticks x 5 runs")
    say("    Molecule = a core packet (8 channel values) every 10 ticks; change packets (field nodes: channel + change)")
    NCH7, KEY7, NT = 8, 10, 4000

    def nodes_to_bits(nodes, ham):
        if ham:
            return [(ham_enc(n) >> b) & 1 for n in nodes for b in range(24)]
        return [(n >> b) & 1 for n in nodes for b in range(16)]

    def bits_to_nodes(bits, ham):
        out, bad = [], []
        w = 24 if ham else 16
        for i in range(0, len(bits), w):
            v = sum(bits[i + b] << b for b in range(w))
            if ham:
                d, st = ham_dec(v & 0x3FFFFF); out.append(d); bad.append(st == 2)
            else:
                out.append(v); bad.append(False)
        return out, bad

    def run(design, split_molecule, seed):
        r = np.random.default_rng(seed)
        ham = design in ("V1", "V3"); field = design in ("V2", "V3")
        vals = np.cumsum(r.integers(-3, 4, (NT, NCH7)), 0) + 1000
        right = grey = wrong = 0; nbytes = 0
        r_core = None; r_tag = None
        for t in range(NT):
            v = vals[t]
            is_core = t % KEY7 == 0
            tag = (t // KEY7) & 255
            if is_core:
                nodes_all = [int(x) & 0xFFFF for x in v]
                parts = [nodes_all[:4], nodes_all[4:]] if split_molecule else [nodes_all]
            else:
                d = v - vals[t - t % KEY7]
                nodes_all = [((c & 7) << 13) | (int(d[c]) & 0x1FFF) for c in range(NCH7)]
                parts = [nodes_all]
            shown = [None] * NCH7
            got_core = [None] * NCH7
            for pi, nodes in enumerate(parts):
                seq_node = ((t & 0xFF) << 8) | (tag if field else 0)
                payload = [seq_node] + nodes
                bits = nodes_to_bits(payload, ham)
                crc = binascii.crc_hqx(struct.pack(f">{len(payload)}H", *payload), 0xFFFF) if field else None
                if field:
                    bits += nodes_to_bits([crc], ham)
                nbytes += -(-len(bits) // 8) + 1           # +1 byte packet header (kind, length)
                if r.random() < 0.10:
                    continue                               # lost
                bits = list(bits)
                for i in range(len(bits)):
                    if r.random() < 1e-3:
                        bits[i] ^= 1
                if r.random() < 0.02:                      # a burst: ~12 bits, half flipped
                    s0 = int(r.integers(0, max(1, len(bits) - 12)))
                    for i in range(s0, min(len(bits), s0 + 12)):
                        if r.random() < 0.5:
                            bits[i] ^= 1
                dn, bad = bits_to_nodes(bits, ham)
                if field:
                    ok = (binascii.crc_hqx(struct.pack(f">{len(dn) - 1}H", *dn[:-1]), 0xFFFF) == dn[-1]) and not any(bad)
                    if not ok:
                        continue                           # the field check failed: the whole part goes grey
                rx_tag = dn[0] & 0xFF
                body, bodybad = dn[1:1 + len(nodes)], bad[1:1 + len(nodes)]
                if is_core:
                    off = 4 * pi if split_molecule else 0
                    for j, x in enumerate(body):
                        if not bodybad[j]:
                            got_core[off + j] = x
                else:
                    for j, x in enumerate(body):
                        if bodybad[j]:
                            continue
                        c = (x >> 13) & 7
                        dd = x & 0x1FFF
                        dd = dd - 0x2000 if dd >= 0x1000 else dd
                        if r_core is None or r_core[c] is None:
                            continue
                        if field and rx_tag != r_tag:
                            continue                       # names a core I don't hold: grey, never attach
                        shown[c] = r_core[c] + dd
            if is_core:
                # V0/V1 keep whatever core values arrived; with the field, the tag says which core they belong to
                if any(x is not None for x in got_core):
                    if r_core is None or field:
                        r_core = [None] * NCH7 if field else (r_core or [None] * NCH7)
                    for c in range(NCH7):
                        if got_core[c] is not None:
                            r_core[c] = got_core[c]
                    r_tag = tag
                elif field:
                    r_core = None
                for c in range(NCH7):
                    shown[c] = r_core[c] if (r_core is not None and got_core[c] is not None) else None
            for c in range(NCH7):
                if shown[c] is None:
                    grey += 1
                elif shown[c] == int(v[c]) & 0xFFFF:
                    right += 1
                else:
                    wrong += 1
        n = NT * NCH7
        return nbytes / NT, 100 * right / n, 100 * grey / n, 100 * wrong / n

    res = {}
    names = {"V0": "nothing", "V1": "layer 1 only (belt per node)", "V2": "layer 2 only (electric field)",
             "V3": "both layers"}
    say(f"    {'design':34s} {'B/tick':>7s} {'right %':>8s} {'grey %':>7s} {'WRONG %':>8s}")
    for dsg in ("V0", "V1", "V2", "V3"):
        m = np.mean([run(dsg, False, 40 + s) for s in range(5)], 0); res[dsg] = m
        say(f"    {dsg + ' ' + names[dsg]:34s} {m[0]:7.1f} {m[1]:8.2f} {m[2]:7.2f} {m[3]:8.3f}")
    verdict("T7a V0 and V1 show wrong values", res["V0"][3] > 0 and res["V1"][3] > 0,
            f"V0 {res['V0'][3]:.3f}%, V1 {res['V1'][3]:.3f}%")
    verdict("T7b V2 and V3 show 0 wrong", res["V2"][3] == 0 and res["V3"][3] == 0, f"V2 {res['V2'][3]:.3f}%, V3 {res['V3'][3]:.3f}%")
    verdict("T7c V3 greys less than V2", res["V3"][2] < res["V2"][2], f"V3 {res['V3'][2]:.2f}% vs V2 {res['V2'][2]:.2f}%")
    # T7d: molecule bigger than one packet (the core split over 2 packets): an electric field per PACKET (each half has
    # its own check + the core tag, so each half stands alone) vs ONE field around the whole molecule (both halves needed)
    per_pkt = np.mean([run("V3", True, 40 + s) for s in range(5)], 0)
    r = np.random.default_rng(77)
    trials = 200000
    a, b = r.random(trials) >= 0.1, r.random(trials) >= 0.1
    grey_pp = 100 * (1 - (a.mean() + b.mean()) / 2)          # each half: grey only if that half is lost
    grey_pm = 100 * (1 - (a & b).mean())                      # whole molecule: grey if either half is lost
    say(f"    core readings when a molecule is split over 2 packets (loss only): field per packet -> {grey_pp:.1f}% grey; "
        f"one field around the whole molecule -> {grey_pm:.1f}% grey")
    say(f"    full simulation, field per packet, split cores, flips + loss: wrong {per_pkt[3]:.3f}%, grey {per_pkt[2]:.2f}% of all readings")
    verdict("T7d field per packet greys less than one per molecule, 0 wrong", grey_pp < grey_pm and per_pkt[3] == 0,
            f"{grey_pp:.1f}% vs {grey_pm:.1f}% grey; wrong {per_pkt[3]:.3f}%")


def main():
    say(__doc__.split("Run:")[0].strip())
    t4(); t5(); t6(); t7()
    open(os.path.join(HERE, "bh_atom_tests2_results.txt"), "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
