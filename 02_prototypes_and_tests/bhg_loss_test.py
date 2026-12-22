#!/usr/bin/env python3
"""
bhg_loss_test.py - how well does BHG survive lost packets?

Uses the dashboard encoder/receiver from bhg_ui_encoder.py, drops packets on
purpose, and checks every reading on the screen, every frame.

PROTECTIONS TESTED
  1. none                 keep decoding, no idea anything was lost
  2. core resends         every frame, one reading or one color is re-sent in
                          full (absolute state), so a lost update heals itself
  3. freeze + resync      receiver notices the gap, grays out the whole screen,
                          and asks the sender for a full refresh
  4. shield(4 frames)     every 4 packets get 2 extra "sum" packets (erasure
                          code), so any 2 lost out of those 6 are rebuilt with
                          math; freeze + resync only if more are lost.
                          Catch: the receiver must WAIT for the sums.
  5. shield(in frame)     same math, but each frame is cut into 4 slices + 2
                          sums sent together, so nothing has to wait
  6. shield(in)+resend+flags
                          in-frame shield + core resends + per-reading freshness: after
                          a loss, readings that might be wrong are grayed out
                          one by one until their own resend arrives.
                          Never asks the sender for anything.

EACH READING, EACH FRAME, IS SCORED
  live+right  shown as live, and matches the sender exactly
  grayed      receiver KNOWS it may be out of date and shows it grayed out
  WRONG       shown as live but actually wrong (the dangerous one)

THE SHIELD MATH (same idea as x + y = 10, x - y = 2)
  sum 1 = A xor B xor C xor D
  sum 2 = 1*A xor 2*B xor 4*C xor 8*D      (multiplication in GF(256))
  Two different equations -> any 2 missing packets can be solved for.

Run: python3 bhg_loss_test.py   (needs bhg_ui_encoder.py in the same folder)
"""
import struct

import numpy as np

from bhg_ui_encoder import Encoder, Receiver, Telemetry, build_scene, PALETTE

# ---------------------------------------------------------------------------
# GF(256) arithmetic - byte math where every number has an inverse
# ---------------------------------------------------------------------------
def _gf_tables():
    exp, log = [0] * 512, [0] * 256
    x = 1
    for i in range(255):
        exp[i], log[x] = x, i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    mul = np.zeros((256, 256), np.uint8)
    for a in range(1, 256):
        for b in range(1, 256):
            mul[a, b] = exp[log[a] + log[b]]
    inv = [0] + [exp[(255 - log[a]) % 255] for a in range(1, 256)]
    return mul, inv

MUL, INV = _gf_tables()
K = 4                         # data packets per group
COEF = [1, 2, 4, 8]           # weights for sum 2 (must all differ)

# ---------------------------------------------------------------------------
# Erasure shield: 4 data packets + 2 sum packets per group
# Pellet header: [group 2B][index 1B]  (index 0-3 data, 4-5 sums)
# ---------------------------------------------------------------------------
class ShieldSender:
    def __init__(self):
        self.buf, self.group = [], 0

    def send(self, pkt):
        idx = len(self.buf)
        self.buf.append(pkt)
        pellets = [struct.pack(">HB", self.group, idx) + pkt]
        if len(self.buf) == K:
            L = max(len(p) for p in self.buf)
            data = np.zeros((K, L), np.uint8)
            for i, p in enumerate(self.buf):
                data[i, :len(p)] = np.frombuffer(p, np.uint8)
            s0 = np.bitwise_xor.reduce(data, axis=0)
            s1 = np.zeros(L, np.uint8)
            for i in range(K):
                s1 ^= MUL[COEF[i]][data[i]]
            pellets.append(struct.pack(">HB", self.group, K) + s0.tobytes())
            pellets.append(struct.pack(">HB", self.group, K + 1) + s1.tobytes())
            self.buf, self.group = [], self.group + 1
        return pellets

class ShieldReceiver:
    def __init__(self):
        self.groups, self.next, self.rebuilt = {}, (0, 0), 0

    def _advance(self):
        g, i = self.next
        self.next = (g, i + 1) if i + 1 < K else (g + 1, 0)

    def _rebuild(self, g):
        grp = self.groups.get(g, {})
        miss = [i for i in range(K) if i not in grp]
        s = [grp.get(K), grp.get(K + 1)]
        if len(miss) > sum(x is not None for x in s):
            return None
        L = len(next(x for x in s if x is not None))
        pad = lambda b: np.pad(np.frombuffer(b, np.uint8), (0, L - len(b)))
        known = {i: pad(grp[i]) for i in range(K) if i in grp}
        s0 = s1 = None
        if s[0] is not None:
            s0 = pad(s[0]).copy()
            for a in known.values():
                s0 ^= a
        if s[1] is not None:
            s1 = pad(s[1]).copy()
            for i, a in known.items():
                s1 ^= MUL[COEF[i]][a]
        res = {}
        if len(miss) == 1:
            i = miss[0]
            res[i] = s0 if s0 is not None else MUL[INV[COEF[i]]][s1]
        else:                                   # two unknowns, two equations
            i, j = miss
            xi = MUL[INV[COEF[i] ^ COEF[j]]][s1 ^ MUL[COEF[j]][s0]]
            res[i], res[j] = xi, s0 ^ xi
        out = {}
        for i, x in res.items():                # trim padding using BHG's own length field
            ln = struct.unpack(">H", x[4:6].tobytes())[0]
            out[i] = x[:6 + ln + 2].tobytes()
        self.rebuilt += len(out)
        return out

    def receive(self, pellets, tick):
        """Returns (BHG packets ready in order, still_waiting_for_a_rebuild)."""
        for pl in pellets:
            g, idx = struct.unpack(">HB", pl[:3])
            self.groups.setdefault(g, {})[idx] = pl[3:]
        ready = []
        while True:
            g, i = self.next
            if g * K + i > tick:                # not sent yet
                return ready, False
            grp = self.groups.setdefault(g, {})
            if i in grp:
                ready.append(grp[i]); self._advance(); continue
            if tick < g * K + K - 1:            # sums for this group not sent yet
                return ready, True
            fixed = self._rebuild(g)
            if fixed:
                grp.update(fixed); continue
            self._advance()                     # too many lost: give up on it

class FrameShieldSender:
    """Shield INSIDE each frame: cut the frame into 4 slices + 2 sum slices,
    all sent at once. Any 2 of the 6 can be lost and nothing has to wait."""
    def __init__(self):
        self.n = 0

    def send(self, pkt):
        L = -(-len(pkt) // K)
        data = np.zeros(K * L, np.uint8)
        data[:len(pkt)] = np.frombuffer(pkt, np.uint8)
        data = data.reshape(K, L)
        s0 = np.bitwise_xor.reduce(data, axis=0)
        s1 = np.zeros(L, np.uint8)
        for i in range(K):
            s1 ^= MUL[COEF[i]][data[i]]
        hdr = lambda i: struct.pack(">HB", self.n & 0xFFFF, i)
        pellets = [hdr(i) + data[i].tobytes() for i in range(K)]
        pellets += [hdr(K) + s0.tobytes(), hdr(K + 1) + s1.tobytes()]
        self.n += 1
        return pellets

class FrameShieldReceiver:
    def __init__(self):
        self.rebuilt = 0

    def receive(self, pellets, tick):
        got = {}
        for pl in pellets:
            g, idx = struct.unpack(">HB", pl[:3])
            if g == tick & 0xFFFF:
                got[idx] = np.frombuffer(pl[3:], np.uint8)
        miss = [i for i in range(K) if i not in got]
        s0, s1 = got.get(K), got.get(K + 1)
        if len(miss) > (s0 is not None) + (s1 is not None):
            return [], False                    # more than the shield can fix
        if miss:
            self.rebuilt += 1
            known = {i: got[i] for i in range(K) if i in got}
            if s0 is not None:
                s0 = s0.copy()
                for a in known.values():
                    s0 ^= a
            if s1 is not None:
                s1 = s1.copy()
                for i, a in known.items():
                    s1 ^= MUL[COEF[i]][a]
            if len(miss) == 1:
                i = miss[0]
                got[i] = s0 if s0 is not None else MUL[INV[COEF[i]]][s1]
            else:
                i, j = miss
                xi = MUL[INV[COEF[i] ^ COEF[j]]][s1 ^ MUL[COEF[j]][s0]]
                got[i], got[j] = xi, s0 ^ xi
        pkt = b"".join(got[i].tobytes() for i in range(K))
        ln = struct.unpack(">H", pkt[4:6])[0]
        return [pkt[:6 + ln + 2]], False

# ---------------------------------------------------------------------------
# Per-reading freshness (the timestamp idea)
# ---------------------------------------------------------------------------
class ReadingReceiver(Receiver):
    """After any loss, every reading is marked suspect (grayed) until its own
    full resend arrives. Readings heal one at a time; nothing is requested."""
    def __init__(self):
        super().__init__(recover=False)
        self.suspect, self.pal_suspect = set(), set(range(16))
        self.last_defined, self.last_pal = set(), set()

    def mark_all(self):
        self.suspect |= set(self.objs)
        self.pal_suspect |= set(range(16))

    def receive(self, pkt):
        (seq,) = struct.unpack(">H", pkt[2:4])
        if self.expect is not None and seq != self.expect:
            self.mark_all()
        super().receive(pkt)
        self.suspect -= self.last_defined
        self.pal_suspect -= self.last_pal

# ---------------------------------------------------------------------------
# Lossy channels
# ---------------------------------------------------------------------------
class RandomLoss:
    def __init__(self, p, rng):
        self.p, self.rng, self.n, self.lost_n = p, rng, 0, 0
    def lost(self):
        self.n += 1
        x = self.rng.random() < self.p
        self.lost_n += x
        return x

class BurstLoss:
    """Gilbert-Elliott model: mostly fine, sometimes a bad patch where most packets die."""
    def __init__(self, rng, p_gb=0.02, p_bg=0.25, loss_bad=0.7, loss_good=0.002):
        self.rng, self.p_gb, self.p_bg = rng, p_gb, p_bg
        self.loss_bad, self.loss_good, self.bad = loss_bad, loss_good, False
        self.n, self.lost_n = 0, 0
    def lost(self):
        self.n += 1
        r = self.rng.random()
        self.bad = (r >= self.p_bg) if self.bad else (r < self.p_gb)
        x = self.rng.random() < (self.loss_bad if self.bad else self.loss_good)
        self.lost_n += x
        return x

# ---------------------------------------------------------------------------
# Simulation + scoring (per reading, per frame)
# ---------------------------------------------------------------------------
KEYS = ("kind", "layer", "color", "style", "x", "y", "w", "h", "r", "text", "samples")

def norm(o):
    return tuple(tuple(o[k]) if k == "samples" else o.get(k) for k in KEYS if k in o)

CONFIGS = [
    dict(name="none", detect=None, refresh=False, shield=None),
    dict(name="core resends", detect=None, refresh=True, shield=None),
    dict(name="freeze + resync", detect="screen", refresh=False, shield=None),
    dict(name="shield(4 frames)+resync", detect="screen", refresh=False, shield="across"),
    dict(name="shield(in frame)+resync", detect="screen", refresh=False, shield="inside"),
    dict(name="shield(in)+resend+flags", detect="reading", refresh=True, shield="inside"),
]
SHIELDS = {"across": (ShieldSender, ShieldReceiver), "inside": (FrameShieldSender, FrameShieldReceiver)}

def run(cfg, loss, delay, frames=1800, seed=0):
    rng = np.random.default_rng(seed)
    fwd = RandomLoss(loss[1], rng) if loss[0] == "random" else BurstLoss(rng)
    back = RandomLoss(loss[1] if loss[0] == "random" else 0.05, rng)
    tele, enc = Telemetry(), Encoder(PALETTE)
    rx = ReadingReceiver() if cfg["detect"] == "reading" else Receiver(recover=cfg["detect"] == "screen")
    if cfg["detect"] == "screen":
        rx.stale = True                         # no picture yet: wait for a full refresh
    stx, srx = ((SHIELDS[cfg["shield"]][0](), SHIELDS[cfg["shield"]][1]())
                if cfg["shield"] else (None, None))
    items, rot, requests, last_key, need_key = None, 0, [], -1, True
    s = dict(correct=0, grayed=0, wrong=0, bytes=0, resyncs=-1, n=0)
    for t in range(frames):
        f = tele.step(t)
        scene = build_scene(f, tele)
        if items is None:
            items = [("pal", i) for i in range(len(PALETTE))] + [("obj", o) for o in sorted(scene)]
        for arr, gen in requests:               # refresh requests reaching the sender
            if arr == t and gen > last_key:
                need_key = True
        requests = [r for r in requests if r[0] > t]
        kw = {}
        if cfg["refresh"] and not need_key:
            kind, val = items[rot % len(items)]
            rot += 1
            kw = {"refresh_palette": [val]} if kind == "pal" else {"refresh_ids": [val]}
        pkt = enc.encode(scene, keyframe=need_key, **kw)
        if need_key:
            s["resyncs"] += 1
            last_key, need_key = t, False
        pellets = stx.send(pkt) if stx else [pkt]
        s["bytes"] += sum(len(p) for p in pellets)
        arrived = [p for p in pellets if not fwd.lost()]
        ready, waiting = srx.receive(arrived, t) if srx else (arrived, False)
        for p in ready:
            rx.receive(p)
        missed = not ready and not waiting      # expected an update this tick, none came
        if cfg["detect"] == "screen":
            if missed:
                rx.stale = True
            if rx.stale and not back.lost():
                requests.append((t + delay, t))
        elif cfg["detect"] == "reading" and missed:
            rx.mark_all()
        rx.want_keyframe = False
        frame_flag = cfg["detect"] is not None and (
            (cfg["detect"] == "screen" and rx.stale) or missed or waiting)
        for oid, o in scene.items():
            r = rx.objs.get(oid)
            flag = frame_flag
            if cfg["detect"] == "reading":
                flag = flag or r is None or oid in rx.suspect or o["color"] in rx.pal_suspect
            s["n"] += 1
            if flag:
                s["grayed"] += 1
            elif (r is not None and norm(o) == norm(r)
                  and tuple(rx.pal[o["color"]]) == tuple(PALETTE[o["color"]])):
                s["correct"] += 1
            else:
                s["wrong"] += 1
    s["loss"] = fwd.lost_n / fwd.n
    s["rebuilt"] = srx.rebuilt if srx else 0
    s["bpf"] = s["bytes"] / frames
    return s

def main():
    for cfg in CONFIGS:                         # sanity: no loss -> every reading right
        r = run(cfg, ("random", 0.0), 1, frames=300)
        assert r["correct"] == r["n"], (cfg["name"], r)
    print("sanity check: with no loss, all 6 setups show every reading live and right\n")

    frames, seeds = 1800, (1, 2, 3)
    losses = [("random", 0.02), ("random", 0.10), ("random", 0.25), ("burst", None)]
    cache = {}
    for delay, label in [(1, "MOON BASE: asking again takes 1 frame (17 ms)"),
                         (156, "SLOW LINK: asking again takes 2.6 s (Earth-Moon round trip)")]:
        print(f"=== {label} ===   30 s at 60 Hz, 3 runs averaged, scored per reading")
        print(f"{'loss':<12}{'protection':<25}{'live+right':>11}{'grayed':>8}{'WRONG':>8}"
              f"{'B/frame':>9}{'resyncs':>8}")
        for loss in losses:
            for cfg in CONFIGS:
                asks = cfg["detect"] == "screen"
                if not asks and delay != 1 and cfg["detect"] != "reading":
                    continue
                key = (cfg["name"], loss, delay if asks else 0)
                if key not in cache:
                    cache[key] = [run(cfg, loss, delay, frames, sd) for sd in seeds]
                rs = cache[key]
                avg = lambda k: np.mean([r[k] for r in rs])
                name = (f"{loss[1]:.0%} random" if loss[0] == "random"
                        else f"burst ~{avg('loss'):.0%}")
                print(f"{name:<12}{cfg["name"]:<25}"
                      f"{avg('correct') / avg('n'):>11.1%}{avg('grayed') / avg('n'):>8.1%}"
                      f"{avg('wrong') / avg('n'):>8.1%}{avg('bpf'):>9.0f}{avg('resyncs'):>8.0f}")
            print()

if __name__ == "__main__":
    main()
