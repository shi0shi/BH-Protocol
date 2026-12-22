#!/usr/bin/env python3
"""bh_atom_tests.py - BH Atom rulebook draft 2 tests T1-T3 (Oct 21, 2026). Predictions were written in the rulebook
(section 6) BEFORE these ran; they are repeated here word for word so they can't be moved afterwards.

T1. BOND ONLY IF IT PAYS (rule B3), on colour channels, .bhi v2 pixel coder, exact mode.
  T1a photos: bonding red and blue to green saves at least 5% on every picture -> rule B3 bonds
  T1b three unrelated photos as R, G, B: the bond saves less than 1% (or costs) -> rule B3 refuses
  T1c evaporation: green = pure noise (hot), red/blue = a photo (cold): bonding costs at least 5% MORE
T2. TEMPERATURE PICKS THE LAYOUT + MODE SAID OUT LOUD (rules D2, D3), moon-base panel, 10% loss, 20 runs
  G  changes measured from the last CORE (each change packet names its core: a declared link) + ask:
     right within 5 points of flat (90.1%) and at least 1.5x smaller than flat, 0 wrong   (= P4 again)
  H  each channel picks flat or changes-from-core by its own temperature; the choice is written in each core
     packet (checkpoint): no bigger than G, right within 5 points of flat, 0 wrong
  Control: the receiver WORKS OUT the modes from the data it got (draft 1's C3): shows wrong values (> 0)
T3. DEPENDENCY POLICY (rule C), picture strips (64 rows), exact mode, 10% of strips lost, 40 loss patterns
  S0 strict isolation  S1 library link (shared starting odds)  S2 declared link to the strip above
  S3 hidden link (S2's file, receiver uses whatever it has)
  S1 recovers at least half of the bytes S0 loses vs S2; S2 smallest but greys at least 3x as many pixels as S0;
  S0, S1, S2 show 0 wrong pixels; S3 shows wrong pixels.
Run: python bh_atom_tests.py <path to bho_chip folder> <path to test pictures folder>
"""
import io
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhcore as B  # noqa: E402

OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


def verdict(name, ok, detail):
    say(f"  {name}: {'PASS' if ok else 'FAIL'}  ({detail})")
    return ok


# =============================================================================== T1
def t1(pics_dir):
    say("\nT1. Bond only if it pays (colour channels, exact .bhi v2 pixel coder)")
    def cost(img, bond):
        st, rec = B.pixel_encode(img, 0, B.F_BOND if bond else 0)
        assert (rec == img).all()
        return sum(map(len, st))
    ok_a = True
    for n in ("cat", "astronaut", "coffee", "carpet", "room"):
        im = np.array(Image.open(os.path.join(pics_dir, n + ".png")).convert("RGB"))
        a, b = cost(im, False), cost(im, True)
        s = 100 * (a - b) / a
        ok_a &= s >= 5
        say(f"    {n:10s} apart {a:10,d}  bonded {b:10,d}  saving {s:5.1f}%  -> rule B3 {'bonds' if b < a else 'refuses'}")
    verdict("T1a photos save >= 5%", ok_a, "every photo")
    from skimage import data, color
    g1 = data.camera()[:400, :512]
    g2 = (color.rgb2gray(data.astronaut()) * 255).astype(np.uint8)[:400, :512]
    g3 = (color.rgb2gray(data.coffee()) * 255).astype(np.uint8)[:400, :512]
    mix = np.ascontiguousarray(np.stack([g1, g2, g3], 2))
    a, b = cost(mix, False), cost(mix, True)
    s = 100 * (a - b) / a
    verdict("T1b unrelated channels save < 1%", s < 1, f"apart {a:,} bonded {b:,} saving {s:.1f}% -> rule B3 {'bonds' if b < a else 'refuses'}")
    cat = np.array(Image.open(os.path.join(pics_dir, "cat.png")).convert("RGB"))
    hot = cat.copy(); hot[..., 1] = np.random.default_rng(5).integers(0, 256, cat.shape[:2], dtype=np.uint8)
    a, b = cost(hot, False), cost(hot, True)
    s = 100 * (b - a) / a
    verdict("T1c hot green + cold red/blue: bonding costs >= 5% more", s >= 5, f"apart {a:,} bonded {b:,} = {s:+.1f}%")


# =============================================================================== T2
def t2(bho_dir):
    sys.path.insert(0, bho_dir)
    from make_stream import CHANNELS, Slots, telemetry, zz
    import binascii
    import struct
    NCH = len(CHANNELS); KEY = 20

    def wrap(body, key, seq):
        head = bytes([(0x80 if key else 0) | (seq & 127), len(body) // 2])
        pkt = head + body
        return len(pkt + struct.pack(">H", binascii.crc_hqx(pkt, 0xFFFF)))

    def slot_bits(v):
        return 5 if zz(v) < 31 else 5 + 5 * max(1, -(-(zz(v) - 31).bit_length() // 4))

    def core_pred(core, slope, c, dt):
        return core[c] + (slope[c] * dt if CHANNELS[c][2] == 1 else 0)

    def enc_flat(vals):
        sizes = []
        for t, v in enumerate(vals):
            s = Slots()
            for x in v:
                s.ue(zz(int(x)))
            sizes.append(wrap(s.nodes(), True, t))
        return sizes

    def run_layout(vals, lost, layout, receiver_infers=False):
        """G / H encoder + receiver in one loop. Returns (bytes/update, right%, grey%, wrong%)."""
        n = len(vals); sizes = []
        core = slope = None; core_t = -10 ** 9; core_seq = -1
        modes = [1] * NCH                    # 1 = changes from core, 0 = flat
        temp = [5.0] * NCH                   # temperature: fading average of bits per reading (changes from core)
        r_temp = [5.0] * NCH                 # the receiver's own guess of temperature (control only)
        ask_at = set()
        # receiver state
        r_core = r_slope = None; r_core_seq = -2; r_modes = [1] * NCH; shown = None; live = False
        right = grey = wrong = 0
        prev_v = None
        for t in range(n):
            v = [int(x) for x in vals[t]]
            key = core is None or t - core_t >= KEY or t in ask_at
            s = Slots()
            if key:
                if layout == "H":
                    modes = [1 if temp[c] < slot_bits(v[c]) else 0 for c in range(NCH)]
                core = list(v); slope = [v[c] - prev_v[c] if prev_v else 0 for c in range(NCH)]
                core_t = t; core_seq = t
                for c in range(NCH):
                    s.ue(zz(core[c])); s.ue(zz(slope[c])) if CHANNELS[c][2] == 1 else None
                if layout == "H" and not receiver_infers:
                    s.ue(sum(m << i for i, m in enumerate(modes)) & 31); s.ue(sum(m << i for i, m in enumerate(modes)) >> 5)
                size = wrap(s.nodes(), True, t)
                msg = ("core", list(core), list(slope), list(modes), t)
            else:
                body = []
                for c in range(NCH):
                    r = v[c] - core_pred(core, slope, c, t - core_t)
                    if modes[c]:
                        s.ue(zz(r)); body.append(r)
                    else:
                        s.ue(zz(v[c])); body.append(v[c])
                size = wrap(s.nodes(), False, t) + 1          # +1 byte: which core it leans on (declared link)
                msg = ("chg", body, core_seq)
            # sender's temperature: bits a change-from-core reading costs (fading average, new readings count more)
            for c in range(NCH):
                r = v[c] - core_pred(core, slope, c, t - core_t) if not key else 0
                temp[c] = 0.9 * temp[c] + 0.1 * slot_bits(r)
            sizes.append(size); prev_v = v
            # ---- receiver
            if lost[t]:
                live = False
                if msg[0] == "core":
                    ask_at.add(t + 2)          # receiver sees a change naming a core it doesn't have, asks; 1 tick round trip
            else:
                if msg[0] == "core":
                    _, r_core, r_slope, md, r_core_seq = msg
                    if layout == "H" and receiver_infers:
                        r_modes = [1 if r_temp[c] < slot_bits(r_core[c]) else 0 for c in range(NCH)]
                    else:
                        r_modes = list(md)
                    shown = list(r_core); live = True; r_ct = t
                    for c in range(NCH):
                        r_temp[c] = 0.9 * r_temp[c] + 0.1 * slot_bits(0)     # same update rule as the sender
                else:
                    _, body, ref = msg
                    if ref != r_core_seq or r_core is None:
                        live = False
                    else:
                        shown = [body[c] + (core_pred(r_core, r_slope, c, t - r_ct) if r_modes[c] else 0) for c in range(NCH)]
                        live = True
                        for c in range(NCH):
                            rr = shown[c] - core_pred(r_core, r_slope, c, t - r_ct)
                            r_temp[c] = 0.9 * r_temp[c] + 0.1 * slot_bits(rr)
            for c in range(NCH):
                if not live or shown is None:
                    grey += 1
                elif shown[c] == v[c]:
                    right += 1
                else:
                    wrong += 1
        tot = n * NCH
        return np.mean(sizes), 100 * right / tot, 100 * grey / tot, 100 * wrong / tot

    def flat_score(vals, lost):
        right = sum((not lost[t]) for t in range(len(vals))) * NCH
        return np.mean(enc_flat(vals)), 100 * right / (len(vals) * NCH), 100 - 100 * right / (len(vals) * NCH), 0.0

    panel = telemetry()
    rng = np.random.default_rng(7)
    mixed = panel.copy()                       # same panel, but CO2 and POWER get noisy bursts (a pump starting)
    for c in (1, 5):
        t = 0
        while t < len(mixed):
            t += int(rng.integers(30, 90)); L = int(rng.integers(20, 40))
            mixed[t:t + L, c] = mixed[t:t + L, c] + rng.integers(-400, 400, len(mixed[t:t + L]))
            t += L
    noise = np.stack([np.random.default_rng(4 + c).integers(0, 3000, len(panel)) for c in range(NCH)], 1)
    say("\nT2. Temperature picks the layout; mode said out loud (moon-base panel, 10% loss, 20 runs)")
    res = {}
    for dname, vals in (("panel", panel), ("panel with noisy bursts", mixed), ("pure noise", noise)):
        rows = {"A flat": [], "G changes-from-core + ask": [], "H temperature switch + ask": [], "control: receiver guesses modes": []}
        for sd in range(20):
            lost = np.random.default_rng(1000 + sd).random(len(vals)) < 0.10; lost[0] = False
            rows["A flat"].append(flat_score(vals, lost))
            rows["G changes-from-core + ask"].append(run_layout(vals, lost, "G"))
            rows["H temperature switch + ask"].append(run_layout(vals, lost, "H"))
            rows["control: receiver guesses modes"].append(run_layout(vals, lost, "H", receiver_infers=True))
        say(f"  {dname}:   {'layout':34s} {'B/update':>8s} {'right %':>8s} {'grey %':>7s} {'WRONG %':>8s}")
        for k, r in rows.items():
            m = np.mean(r, 0); res[(dname, k)] = m
            say(f"  {'':{len(dname) + 4}s}{k:34s} {m[0]:8.1f} {m[1]:8.1f} {m[2]:7.1f} {m[3]:8.2f}")
    A = res[("panel", "A flat")]; G_ = res[("panel", "G changes-from-core + ask")]; H_ = res[("panel", "H temperature switch + ask")]
    verdict("T2-G (P4 again): right within 5 points of flat, >= 1.5x smaller, 0 wrong",
            A[1] - G_[1] <= 5 and A[0] / G_[0] >= 1.5 and G_[3] == 0,
            f"flat {A[1]:.1f}% vs G {G_[1]:.1f}%; {A[0] / G_[0]:.2f}x smaller; wrong {G_[3]:.2f}%")
    verdict("T2-H: no bigger than G, right within 5 points of flat, 0 wrong",
            H_[0] <= G_[0] + 1e-9 and A[1] - H_[1] <= 5 and H_[3] == 0,
            f"H {H_[0]:.1f} B vs G {G_[0]:.1f} B; right {H_[1]:.1f}%; wrong {H_[3]:.2f}%")
    C_ = [res[(d, "control: receiver guesses modes")][3] for d in ("panel", "panel with noisy bursts", "pure noise")]
    verdict("T2 control: a receiver that guesses the modes shows wrong values", max(C_) > 0,
            "wrong % on the three data sets: " + ", ".join(f"{c:.2f}" for c in C_))
    nA = res[("pure noise", "A flat")]; nG = res[("pure noise", "G changes-from-core + ask")]; nH = res[("pure noise", "H temperature switch + ask")]
    say(f"  (extra) on pure noise: flat {nA[0]:.1f} B, G {nG[0]:.1f} B, H {nH[0]:.1f} B -> the temperature switch "
        f"{'follows' if nH[0] <= 1.1 * nA[0] else 'does not follow'} the cheaper (flat) way")


# =============================================================================== T3
def t3(pics_dir, train_dirs):
    say("\nT3. Dependency policy (picture strips of 64 rows, exact, 10% of strips lost, 40 loss patterns)")
    # S1's library: starting odds learned on OTHER pictures, averaged (read-only, shared)
    from skimage import data
    lib_imgs = [data.rocket(), data.immunohistochemistry(), data.hubble_deep_field()[:600, :600]]
    for d in train_dirs:
        for f in sorted(os.listdir(d))[:4]:
            if f.endswith(".png"):
                lib_imgs.append(np.array(Image.open(os.path.join(d, f)).convert("RGB"))[::2, ::2])
    odds = np.mean([B.final_odds(np.ascontiguousarray(im), 0, B.F_BOND).astype(np.float64) for im in lib_imgs], 0)
    init = np.clip(np.round(odds), 64, 65472).astype(np.uint16)
    say(f"  library: starting odds from {len(lib_imgs)} other pictures ({2 * len(init):,} bytes, read-only, named by its hash)")
    SR = 64
    tot = {k: [0, 0.0, 0.0, 0.0] for k in ("S0", "S1", "S2", "S3")}
    for n in ("cat", "astronaut", "coffee", "carpet", "room"):
        im = np.array(Image.open(os.path.join(pics_dir, n + ".png")).convert("RGB"))
        if n in ("carpet", "room"):
            im = np.ascontiguousarray(im[::2, ::2])
        cfg = {"S0": (B.F_BOND, None), "S1": (B.F_BOND, init), "S2": (B.F_BOND | B.F_CARRY_STATE | B.F_CARRY_ROW, None)}
        enc = {}
        for k, (fl, ini) in cfg.items():
            st, rec = B.pixel_encode(im, 0, fl, strip_rows=SR, init=ini)
            assert (rec == im).all()
            enc[k] = (st, fl, ini)
        enc["S3"] = (enc["S2"][0], enc["S2"][1] | B.F_HIDDEN, None)
        row = []
        for k, (st, fl, ini) in enc.items():
            nb = sum(map(len, st)); r = g = w_ = 0.0
            for sd in range(40):
                lost = np.random.default_rng(sd).random(len(st)) < 0.10
                if not lost.any():
                    lost[np.random.default_rng(sd).integers(len(st))] = True
                lst = [None if lost[i] else s for i, s in enumerate(st)]
                d, known = B.pixel_decode(lst, im.shape, 0, fl, strip_rows=SR, init=ini)
                bad = (d != im).any(2)
                r += float(((known == 1) & ~bad).mean()); g += float((known == 0).mean()); w_ += float(((known == 1) & bad).mean())
            tot[k][0] += nb; tot[k][1] += r / 40; tot[k][2] += g / 40; tot[k][3] += w_ / 40
            row.append(f"{k} {nb:,}")
        say(f"    {n:10s} " + "  ".join(row))
    say(f"  {'':4s}{'':28s} {'bytes':>10s} {'right %':>8s} {'grey %':>7s} {'WRONG %':>8s}")
    names = {"S0": "S0 strict isolation", "S1": "S1 library link", "S2": "S2 declared link (strip above)", "S3": "S3 hidden link (undeclared)"}
    for k, v in tot.items():
        say(f"    {names[k]:30s} {v[0]:10,d} {100 * v[1] / 5:8.2f} {100 * v[2] / 5:7.2f} {100 * v[3] / 5:8.2f}")
    s0, s1, s2, s3 = (tot[k] for k in ("S0", "S1", "S2", "S3"))
    verdict("S1 recovers at least half of what S0 loses vs S2", (s0[0] - s1[0]) >= 0.5 * (s0[0] - s2[0]),
            f"S0-S2 gap {s0[0] - s2[0]:,} bytes; S1 recovers {s0[0] - s1[0]:,} ({100 * (s0[0] - s1[0]) / max(1, s0[0] - s2[0]):.0f}%)")
    verdict("S2 smallest, but greys at least 3x as many pixels as S0", s2[0] < min(s0[0], s1[0]) and s2[2] >= 3 * s0[2],
            f"grey S2 {100 * s2[2] / 5:.1f}% vs S0 {100 * s0[2] / 5:.1f}% = {s2[2] / max(s0[2], 1e-9):.1f}x")
    verdict("S0, S1, S2 show 0 wrong; S3 shows wrong pixels", s0[3] == 0 and s1[3] == 0 and s2[3] == 0 and s3[3] > 0,
            f"wrong: S0 {100 * s0[3] / 5:.2f}%, S1 {100 * s1[3] / 5:.2f}%, S2 {100 * s2[3] / 5:.2f}%, S3 {100 * s3[3] / 5:.2f}%")
    return init


def main(argv):
    bho = argv[0] if len(argv) > 0 else os.path.join(HERE, "..", "bho_chip")
    pics = argv[1] if len(argv) > 1 else os.path.join(HERE, "..", "testimgs")
    train_dirs = [argv[2]] if len(argv) > 2 else []
    say(__doc__.strip().split("Run:")[0].strip())
    t1(pics)
    t2(bho)
    init = t3(pics, train_dirs)
    open(os.path.join(HERE, "bh_atom_tests_results.txt"), "w").write("\n".join(OUT) + "\n")
    np.save(os.path.join(HERE, "bhi_library_odds.npy"), init)


if __name__ == "__main__":
    main(sys.argv[1:])
