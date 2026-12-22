#!/usr/bin/env python3
"""
bhg_overlay_v2.py - the HUD/telemetry overlay stream, with stacked tricks.

v1 (bhg_ui_encoder.py) sends changed objects as 2-byte nodes. v2 stacks:

  1. TEMPLATES      text like "ALT 2,801 m" is stored once as a template
                    ("ALT # m") in the shared library; updates send only the number.
  2. PREDICTION     both sides guess each number from its history (hold / straight
                    line / curve). They pick the guesser that has been right lately
                    by themselves - zero bits ("grids talk", but over time).
  3. SKIP_N         only surprises are sent; runs of correct guesses cost one
                    small "skip N" code (your Skip_N primitive).
  4. NO IDs         fields go in a fixed order, so no object IDs are needed
                    (same lesson as the coordinate tax).
  5. MORSE CODE     small numbers get short codes (Exp-Golomb, the same fixed
                    code H.264 uses for its headers). Fixed, so no shared
                    learning state can be broken by a lost packet.
  6. SMALL HEADER   4 bytes (key flag + 7-bit seq, length, CRC-16) instead of 8.

Two ways to pack the same content:
  packed  : bit-level codes (smallest)
  aligned : 5-bit slots, three per 2-byte BH node (keeps BH's 16-bit alignment)

Needs bhg_ui_encoder.py and bhg_overlay_demo.py in the same folder.
Run: python3 bhg_overlay_v2.py
"""
import binascii
import re
import struct

import numpy as np

import bhg_overlay_demo as RD
from bhg_ui_encoder import (Encoder as V1Encoder, Receiver as V1Receiver, Telemetry, build_scene,
                            PALETTE as DASH_PAL)

STATIC = ("kind", "layer", "color", "style")
PROPS = {"rect": ("x", "y", "w", "h"), "circle": ("x", "y", "r"), "text": ("x", "y"), "chart": ("x", "y", "w", "h")}
KIND = {"rect": 1, "circle": 2, "text": 3, "chart": 4}
KIND_NAME = {v: k for k, v in KIND.items()}
NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

# ---------------------------------------------------------------------------
# Text templates: "ALT   2,801 m" -> ("ALT   \0 m", [2801], [(decimals, zero-pad, commas)])
# ---------------------------------------------------------------------------
def fmtnum(v, fmt):
    d, pad, grp = fmt
    if pad and grp:
        return None
    a = abs(v)
    ip, fp = divmod(a, 10 ** d) if d else (a, 0)
    s = f"{ip:,}" if grp else str(ip)
    if pad:
        s = s.zfill(pad)
    if d:
        s += "." + str(fp).zfill(d)
    return ("-" if v < 0 else "") + s

def split_text(s):
    parts, vals, fmts, last = [], [], [], 0
    for m in NUM_RE.finditer(s):
        tok = m.group()
        body = tok.lstrip("-")
        ip, _, fp = body.partition(".")
        digits = ip.replace(",", "")
        fmt = (len(fp), len(digits) if len(digits) > 1 and digits[0] == "0" else 0, int("," in ip))
        v = int(digits + fp) * (-1 if tok.startswith("-") else 1)
        if fmtnum(v, fmt) != tok:
            continue                                  # can't rebuild exactly: leave it as text
        parts.append(s[last:m.start()]); vals.append(v); fmts.append(fmt); last = m.end()
    parts.append(s[last:])
    return "\0".join(parts), vals, tuple(fmts)

def join_text(tmpl, vals, fmts):
    parts = tmpl.split("\0")
    out = parts[0]
    for p, v, f in zip(parts[1:], vals, fmts):
        out += fmtnum(v, f) + p
    return out

def describe(o):
    vals = [o[k] for k in PROPS[o["kind"]]]
    tmpl, fmts = None, ()
    if o["kind"] == "text":
        tmpl, nums, fmts = split_text(o["text"])
        vals += nums
    if o["kind"] == "chart":
        vals.append(o["count"])
    return tuple(o.get(k) for k in STATIC), tmpl, fmts, vals

# ---------------------------------------------------------------------------
# Prediction: both sides pick the guesser that has been right lately (0 bits)
# ---------------------------------------------------------------------------
class Pred:
    def __init__(self, hist):
        self.h, self.err = list(hist[-3:]), [0.0, 0.0, 0.0]

    def _guesses(self):
        h = self.h
        g0 = h[-1]
        g1 = 2 * h[-1] - h[-2] if len(h) >= 2 else g0
        g2 = 3 * h[-1] - 3 * h[-2] + h[-3] if len(h) >= 3 else g1
        return g0, g1, g2

    def predict(self):
        g = self._guesses()
        return g[min(range(3), key=lambda i: (self.err[i], i))]

    def update(self, v):
        g = self._guesses()
        self.err = [0.75 * e + abs(v - gi) for e, gi in zip(self.err, g)]
        self.h = (self.h + [v])[-3:]

# ---------------------------------------------------------------------------
# Writers / readers: "packed" (Exp-Golomb bits) and "aligned" (5-bit slots in 2-byte nodes)
# ---------------------------------------------------------------------------
class BitW:
    def __init__(self):
        self.b = []
    def ue(self, v):
        v += 1
        self.b += [0] * (v.bit_length() - 1) + [int(c) for c in bin(v)[2:]]
    def byte(self, x):
        self.b += [(x >> (7 - i)) & 1 for i in range(8)]
    def data(self):
        return np.packbits(np.array(self.b, np.uint8)).tobytes() if self.b else b""

class BitR:
    def __init__(self, data):
        self.b, self.p = np.unpackbits(np.frombuffer(data, np.uint8)), 0
    def _bit(self):
        v = int(self.b[self.p]); self.p += 1
        return v
    def ue(self):
        z = 0
        while self._bit() == 0:
            z += 1
        v = 1
        for _ in range(z):
            v = (v << 1) | self._bit()
        return v - 1
    def byte(self):
        x = 0
        for _ in range(8):
            x = (x << 1) | self._bit()
        return x

class SlotW:
    """Values in 5-bit slots; 3 slots per 16-bit BH STACK node (bit 15 = 0)."""
    def __init__(self):
        self.c = []
    def ue(self, v):
        if v < 31:
            self.c.append(v); return
        self.c.append(31); v -= 31
        while True:
            self.c.append((v & 15) | (16 if v >> 4 else 0)); v >>= 4
            if not v:
                break
    def byte(self, x):
        self.c += [x >> 5, x & 31]
    def data(self):
        c = self.c + [0] * (-len(self.c) % 3)
        return b"".join(struct.pack(">H", (c[i] << 10) | (c[i + 1] << 5) | c[i + 2]) for i in range(0, len(c), 3))

class SlotR:
    def __init__(self, data):
        self.c = []
        for (n,) in struct.iter_unpack(">H", data):
            self.c += [(n >> 10) & 31, (n >> 5) & 31, n & 31]
        self.p = 0
    def _s(self):
        v = self.c[self.p]; self.p += 1
        return v
    def ue(self):
        v = self._s()
        if v < 31:
            return v
        out, shift = 0, 0
        while True:
            s = self._s()
            out |= (s & 15) << shift; shift += 4
            if not s & 16:
                return 31 + out
    def byte(self):
        return (self._s() << 5) | self._s()

zz = lambda v: 2 * v if v >= 0 else -2 * v - 1
unzz = lambda z: z // 2 if z % 2 == 0 else -(z + 1) // 2

# ---------------------------------------------------------------------------
# Shared state + one traversal used by both encoder and decoder
# ---------------------------------------------------------------------------
class State:
    def __init__(self):
        self.objs = {}            # oid -> dict(static, tmpl, fmts, vals, preds, samples, spred)

    def as_scene(self):
        out = {}
        for oid, m in self.objs.items():
            o = {k: v for k, v in zip(STATIC, m["static"]) if v is not None}
            names = PROPS[o["kind"]]
            o.update(zip(names, m["vals"][:len(names)]))
            if o["kind"] == "text":
                o["text"] = join_text(m["tmpl"], m["vals"][len(names):], m["fmts"])
            if o["kind"] == "chart":
                o["samples"], o["count"] = list(m["samples"]), m["vals"][-1]
            out[oid] = o
        return out

def run(io, st, scene=None, keyframe=False):
    """Encoding when scene is given (io = writer), decoding otherwise (io = reader)."""
    enc = scene is not None
    if keyframe:
        st.objs = {}
    events = []
    if enc:
        for oid in sorted(st.objs):
            if oid not in scene:
                events.append(oid)
        for oid in sorted(scene):
            o, m = scene[oid], st.objs.get(oid)
            static, tmpl, fmts, vals = describe(o)
            redo = (m is None or m["static"] != static or m["tmpl"] != tmpl or m["fmts"] != fmts
                    or len(vals) != len(m["vals"]))
            if not redo and o["kind"] == "chart":
                k = o["count"] - m["vals"][-1]
                redo = not (0 <= k <= len(o["samples"])) or (m["samples"] + o["samples"][len(o["samples"]) - k:])[-o["w"]:] != o["samples"]
            if redo:
                events.append(oid)
    if enc:
        n_ev = len(events)
        io.ue(n_ev)
    else:
        n_ev = io.ue()
    defined = set()
    for i in range(n_ev):
        oid = events[i] if enc else None
        if enc:
            io.ue(oid)
        else:
            oid = io.ue()
        if enc and oid not in scene:
            io.ue(0); del st.objs[oid]; continue
        if enc:
            o = scene[oid]
            static, tmpl, fmts, vals = describe(o)
            kind = KIND[o["kind"]]; io.ue(kind)
        else:
            kind = io.ue()
            if kind == 0:
                st.objs.pop(oid, None); continue
        kname = KIND_NAME[kind]
        if enc:
            io.ue(o["layer"]); io.ue(o["color"])
            if kname in ("rect", "circle"):
                io.ue(o["style"])
            if kname == "text":
                tb = tmpl.encode()
                io.ue(len(tb))
                for b in tb:
                    io.byte(b)
                io.ue(len(fmts))
                for d, p, g in fmts:
                    io.ue(d); io.ue(p); io.ue(g)
            for v in vals:
                io.ue(zz(v))
            samples = list(o["samples"]) if kname == "chart" else []
            if kname == "chart":
                io.ue(len(samples))
                for s in samples:
                    io.ue(s)
        else:
            layer, color = io.ue(), io.ue()
            style = io.ue() if kname in ("rect", "circle") else None
            static = (kname, layer, color, style)
            tmpl, fmts = None, ()
            if kname == "text":
                tmpl = bytes(io.byte() for _ in range(io.ue())).decode()
                fmts = tuple((io.ue(), io.ue(), io.ue()) for _ in range(io.ue()))
            n = len(PROPS[kname]) + len(fmts) + (1 if kname == "chart" else 0)
            vals = [unzz(io.ue()) for _ in range(n)]
            samples = [io.ue() for _ in range(io.ue())] if kname == "chart" else []
        st.objs[oid] = dict(static=static, tmpl=tmpl, fmts=fmts, vals=list(vals),
                            preds=[Pred([v]) for v in vals], samples=samples,
                            spred=Pred(samples) if samples else None)
        defined.add(oid)

    # ---- field residuals in fixed order, with Skip_N runs of correct guesses ----
    fields = [(oid, i) for oid in sorted(st.objs) if oid not in defined for i in range(len(st.objs[oid]["vals"]))]
    old_count = {oid: m["vals"][-1] for oid, m in st.objs.items() if m["static"][0] == "chart"}
    N, pos = len(fields), 0
    if enc:
        actual = []
        for oid, i in fields:
            actual.append(describe(scene[oid])[3][i])
        res = [a - st.objs[oid]["preds"][i].predict() for (oid, i), a in zip(fields, actual)]
        while True:
            j = next((k for k in range(pos, N) if res[k]), N)
            io.ue(j - pos)
            if j == N:
                break
            io.ue(zz(res[j]) - 1)
            pos = j + 1
        newv = actual
    else:
        res = [0] * N
        while True:
            pos += io.ue()
            if pos >= N:
                break
            res[pos] = unzz(io.ue() + 1)
            pos += 1
        newv = [st.objs[oid]["preds"][i].predict() + r for (oid, i), r in zip(fields, res)]
    for (oid, i), v in zip(fields, newv):
        m = st.objs[oid]
        m["preds"][i].update(v)
        m["vals"][i] = v

    # ---- new chart samples (predicted too) ----
    for oid in sorted(st.objs):
        m = st.objs[oid]
        if oid in defined or m["static"][0] != "chart":
            continue
        k = m["vals"][-1] - old_count[oid]
        new = o_s = scene[oid]["samples"][len(scene[oid]["samples"]) - k:] if enc and k else []
        got = []
        for j in range(k):
            p = m["spred"].predict() if m["spred"] else 128
            if enc:
                io.ue(zz(new[j] - p)); s = new[j]
            else:
                s = p + unzz(io.ue())
            got.append(s)
            if m["spred"] is None:
                m["spred"] = Pred([s])
            else:
                m["spred"].update(s)
        width = m["vals"][2]                       # chart vals = x, y, w, h, count
        m["samples"] = (m["samples"] + got)[-width:]

class EncoderV2:
    def __init__(self, aligned=False):
        self.st, self.seq, self.aligned = State(), 0, aligned

    def encode(self, scene, keyframe=False):
        w = SlotW() if self.aligned else BitW()
        run(w, self.st, scene, keyframe)
        body = w.data()
        self.seq = (self.seq + 1) & 127
        ln = len(body)
        lb = bytes([ln]) if ln < 128 else bytes([0x80 | (ln >> 8), ln & 255])
        head = bytes([(0x80 if keyframe else 0) | self.seq]) + lb + body
        return head + struct.pack(">H", binascii.crc_hqx(head, 0xFFFF))

class ReceiverV2:
    def __init__(self, aligned=False):
        self.st, self.aligned, self.expect = State(), aligned, None
        self.stale, self.want_keyframe = True, False

    def receive(self, pkt):
        head, (crc,) = pkt[:-2], struct.unpack(">H", pkt[-2:])
        if binascii.crc_hqx(head, 0xFFFF) != crc:
            self.stale = self.want_keyframe = True; return
        key, seq = head[0] >> 7, head[0] & 127
        if head[1] & 0x80:
            ln, off = ((head[1] & 0x7F) << 8) | head[2], 3
        else:
            ln, off = head[1], 2
        gap = self.expect is not None and seq != self.expect
        self.expect = (seq + 1) & 127
        if not key and (gap or self.stale):
            self.stale = self.want_keyframe = True       # freeze; ask for a keyframe
            return
        run(SlotR(head[off:off + ln]) if self.aligned else BitR(head[off:off + ln]), self.st, None, bool(key))
        self.stale = False

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
NORM_KEYS = ("kind", "layer", "color", "style", "x", "y", "w", "h", "r", "text")

def norm(sc):
    return {oid: tuple(o.get(k) for k in NORM_KEYS) + (tuple(o.get("samples", ())),) for oid, o in sc.items()}

def rocket_scenes():
    hist = []
    return [RD.hud_scene(t, hist) for t in range(RD.N)]

def dash_scenes(frames=600):
    tele, out, fs = Telemetry(), [], []
    for t in range(frames):
        f = tele.step(t)
        fs.append((dict(f), tele.samples[-1] if tele.samples else None))
        out.append(build_scene(f, tele))
    return out, fs

def v1_bytes(scenes, pal):
    e = V1Encoder(pal)
    return [len(e.encode(s, keyframe=(i == 0))) for i, s in enumerate(scenes)]

def v2_bytes(scenes, aligned):
    e, r = EncoderV2(aligned), ReceiverV2(aligned)
    sizes = []
    for i, s in enumerate(scenes):
        p = e.encode(s, keyframe=(i == 0))
        r.receive(p)
        assert not r.stale and norm(r.st.as_scene()) == norm(s), f"mismatch at frame {i}"
        sizes.append(len(p))
    return sizes

def raw_baselines(fs):
    """Plain telemetry numbers, the usual way: 8 B header + (2 B id + 4 B value) per changed field,
    and the same numbers with prediction + Exp-Golomb (to show these tricks aren't BH-only)."""
    plain, pred = [], []
    preds = {}
    prev = None
    for f, sample in fs:
        vals = {k: (int(round(v * 1000)) if isinstance(v, float) else int(v)) for k, v in f.items()}
        vals["sample_value"] = sample if sample is not None else 0
        if prev is not None:
            changed = sum(vals[k] != prev[k] for k in vals) - (vals["sample"] == prev["sample"])
            plain.append(8 + 6 * changed)
            w = BitW()
            for k in sorted(vals):
                p = preds.setdefault(k, Pred([prev[k]]))
                w.ue(zz(vals[k] - p.predict()))
                p.update(vals[k])
            pred.append(4 + len(w.data()))
        prev = vals
    return plain, pred

def loss_test(scenes, p, seed, v2=True):
    rng = np.random.default_rng(seed)
    if v2:
        e, r = EncoderV2(), ReceiverV2()
    else:
        e, r = V1Encoder(DASH_PAL), V1Receiver(recover=True)
    need_key, req, good = True, None, dict(right=0, frozen=0, wrong=0, bytes=0)
    for t, s in enumerate(scenes):
        if req is not None and req <= t:
            need_key, req = True, None
        pkt = e.encode(s, keyframe=need_key)
        need_key = False
        good["bytes"] += len(pkt)
        if rng.random() >= p:                       # packet arrives
            r.receive(pkt)
        # receiver is behind if it didn't get this frame's packet (or is waiting for a keyframe)
        stale = r.stale or r.expect != ((e.seq + 1) & (127 if v2 else 0xFFFF))
        if stale and req is None and rng.random() >= p:
            req = t + 1
        shown = r.st.as_scene() if v2 else r.objs
        if stale:
            good["frozen"] += 1
        elif norm(shown) == norm(s):
            good["right"] += 1
        else:
            good["wrong"] += 1
    return good

def main():
    print("=== Rocket HUD (5 s, 30 fps): exact match checked every frame ===")
    rs = rocket_scenes()
    a, b, c = v1_bytes(rs, RD.PAL), v2_bytes(rs, False), v2_bytes(rs, True)
    for name, s in (("v1 (2-byte nodes)", a), ("v2 packed", b), ("v2 aligned (2-byte nodes)", c)):
        print(f"{name:<27}{sum(s):>7,} B {np.mean(s[1:]):>6.1f} B/frame {np.mean(s[1:]) * 8 * 30 / 1000:>6.2f} kbit/s"
              f"   (first frame {s[0]} B)")

    print("\n=== Telemetry dashboard (10 s, 60 fps, noisy data): exact match checked every frame ===")
    ds, fs = dash_scenes()
    a, b, c = v1_bytes(ds, DASH_PAL), v2_bytes(ds, False), v2_bytes(ds, True)
    plain, pred = raw_baselines(fs)
    rows = [("v1 (2-byte nodes)", a[1:]), ("v2 packed", b[1:]), ("v2 aligned (2-byte nodes)", c[1:]),
            ("raw numbers, plain", plain), ("raw numbers + same tricks", pred)]
    for name, s in rows:
        print(f"{name:<27}{np.mean(s):>7.1f} B/frame {np.mean(s) * 8 * 60 / 1000:>6.2f} kbit/s   peak {max(s)} B")

    print("\n=== Packet loss, dashboard, resync takes 1 frame (3 runs averaged) ===")
    print(f"{'loss':<6}{'version':<10}{'right':>8}{'frozen':>8}{'WRONG':>8}{'B/frame':>9}")
    for p in (0.02, 0.10):
        for v2 in (False, True):
            rr = [loss_test(ds, p, sd, v2) for sd in (1, 2, 3)]
            tot = len(ds)
            print(f"{p:<6.0%}{('v2' if v2 else 'v1'):<10}"
                  f"{np.mean([x['right'] for x in rr]) / tot:>8.1%}{np.mean([x['frozen'] for x in rr]) / tot:>8.1%}"
                  f"{np.mean([x['wrong'] for x in rr]) / tot:>8.1%}{np.mean([x['bytes'] for x in rr]) / tot:>9.1f}")

if __name__ == "__main__":
    main()
