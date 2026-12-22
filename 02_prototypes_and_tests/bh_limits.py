#!/usr/bin/env python3
"""
bh_limits.py - change ONE rule of the BH node at a time and run everything again.

Current BH node: 16 bits = 1 STACK/BUBBLE bit + three 5-bit slots (31 = escape).
Each variant below changes one thing. For every variant we measure:

  bytes     real BH traffic re-packed with that node layout:
              BHO dashboard (600 frames), BHO rocket HUD (150 frames),
              BHT log messages (Linux log, 1 message per line)
  limits    what still fits in ONE node (31 base primitives, a Vector Ray, a screen
            coordinate, a 1,024-entry letter-group index, BHB's 29 opcodes)
  damage    one random bit flipped in a packet: how many values come out wrong
            if nothing checks the packet (the "current values must never be wrong" rule)

How values are packed (same rule for every layout, generalised from overlay v2):
  a value smaller than the escape fits in one slot; otherwise escape + continuation
  slots, each carrying (slot bits - 1) bits plus a "more" flag.
Run: python3 bh_limits.py
"""
import binascii
import math
import random

import bhg_overlay_v2 as O
from bht_logs import BHT
from bhg_v3_photo import Coder

# ---------------------------------------------------------------------------
# Node layouts
# ---------------------------------------------------------------------------
class Layout:
    def __init__(self, name, node_bits, type_bit, slot_bits, slots, plane_bits=0):
        assert type_bit + plane_bits + slot_bits * slots <= node_bits, name
        self.name, self.N, self.T, self.W, self.S, self.P = name, node_bits, type_bit, slot_bits, slots, plane_bits
        self.esc = (1 << slot_bits) - 1

    # values -> slots
    def put(self, out, kind, v):
        W = self.W
        if kind == "byte":
            for k in range(math.ceil(8 / W) - 1, -1, -1):
                out.append((v >> (k * W)) & self.esc)
            return
        if v < self.esc:
            out.append(v)
            return
        out.append(self.esc)
        v -= self.esc
        pay = W - 1
        while True:
            more = v >> pay
            out.append((v & ((1 << pay) - 1)) | ((1 << pay) if more else 0))
            v = more
            if not v:
                break

    def get(self, slots, pos, kind):
        W = self.W
        if kind == "byte":
            n = math.ceil(8 / W)
            if pos + n > len(slots):
                return None, len(slots)
            v = 0
            for k in range(n):
                v = (v << W) | slots[pos + k]
            return v & 255, pos + n
        if pos >= len(slots):
            return None, pos
        s = slots[pos]
        pos += 1
        if s < self.esc:
            return s, pos
        out, shift, pay = 0, 0, W - 1
        while True:
            if pos >= len(slots) or shift > 40:
                return None, len(slots)
            s = slots[pos]
            pos += 1
            out |= (s & ((1 << pay) - 1)) << shift
            shift += pay
            if not s >> pay:
                return self.esc + out, pos

    # slots -> nodes -> bits
    def pack(self, values):
        sl = []
        for kind, v in values:
            self.put(sl, kind, v)
        sl += [0] * (-len(sl) % self.S)
        bits = []
        for i in range(0, len(sl), self.S):
            node = [0] * self.T + [0] * self.P
            for s in sl[i:i + self.S]:
                node += [(s >> b) & 1 for b in range(self.W - 1, -1, -1)]
            node += [0] * (self.N - len(node))
            bits += node
        return bits

    def unpack(self, bits, kinds):
        """Read values back. A node whose STACK/BUBBLE bit flipped is read as a BUBBLE (skipped)."""
        sl, wrong_plane = [], set()
        for i in range(0, len(bits), self.N):
            node = bits[i:i + self.N]
            if self.T and node[0] == 1:
                continue
            if self.P and any(node[self.T:self.T + self.P]):
                wrong_plane.add(len(sl) // self.S)
            p = self.T + self.P
            for k in range(self.S):
                sl.append(int("".join(map(str, node[p + k * self.W:p + (k + 1) * self.W])), 2))
        out, pos = [], 0
        for kind in kinds:
            start = pos
            v, pos = self.get(sl, pos, kind)
            out.append(None if v is None or start // self.S in wrong_plane else v)
        return out

    def bytes_for(self, values):
        return math.ceil(len(self.pack(values)) / 8)

    # what fits in one node
    def direct(self):
        return self.esc                     # values 0 .. esc-1 fit in one slot

    def limits(self):
        L = {}
        L["primitives"] = "yes" if self.direct() >= 31 else f"no ({self.direct()})"
        if self.S >= 2:
            r = (self.direct() - 1) // 2
            L["vector"] = f"+-{r}"
        else:
            L["vector"] = "2 nodes"
        b = self.N - 1 if self.T else 0
        if b:
            bx, by = (b + 1) // 2, b // 2         # give the extra bit to X (screens are wide)
            sx, sy = 1920 / 2 ** bx, 1080 / 2 ** by
            L["coord"] = f"{sx:.0f} x {sy:.0f} px" if min(sx, sy) >= 1 else "under 1 px"
        else:
            L["coord"] = "no BUBBLE"
        L["groups"] = "yes" if self.W * self.S >= 10 else "no"
        L["opcodes"] = "yes" if self.direct() - 1 >= 29 else f"no ({max(0, self.direct() - 1)})"
        return L

LAYOUTS = [
    Layout("Current BH: 16-bit, 3 slots x 5 bits", 16, 1, 5, 3),
    Layout("Smaller slots: 5 slots x 3 bits", 16, 1, 3, 5),
    Layout("Bigger slots: 2 slots x 7 bits", 16, 1, 7, 2),
    Layout("Nebula: 3 plane bits + 3 x 4 bits", 16, 1, 4, 3, plane_bits=3),
    Layout("No STACK/BUBBLE bit: 4 slots x 4 bits", 16, 0, 4, 4),
    Layout("8-bit node: 1 slot x 7 bits", 8, 1, 7, 1),
    Layout("32-bit node: 3 slots x 10 bits", 32, 1, 10, 3),
]

# ---------------------------------------------------------------------------
# Workloads: the exact values BH dialects send
# ---------------------------------------------------------------------------
class RecordW:
    """Stands in for overlay v2's slot writer and records every value it is given."""
    def __init__(self):
        self.vals = []

    def ue(self, v):
        self.vals.append(("ue", v))

    def byte(self, x):
        self.vals.append(("byte", x))

def overlay_messages(scenes):
    st, msgs = O.State(), []
    for i, s in enumerate(scenes):
        w = RecordW()
        O.run(w, st, s, keyframe=(i == 0))
        msgs.append(w.vals)
    return msgs

def bht_message_bits():
    lines = open("logs/Linux_2k.log", "rb").read().decode("latin-1").split("\n")[:2000]
    st, bits = BHT(), []
    for ln in lines:
        c = Coder()
        st.line(c, ln)
        c.finish()
        bits.append(len(c.out))
    return bits

# ---------------------------------------------------------------------------
def main():
    rng = random.Random(7)
    dash, _ = O.dash_scenes(600)
    work = {"dashboard": overlay_messages(dash), "rocket HUD": overlay_messages(O.rocket_scenes())}
    bht_bits = bht_message_bits()

    # sanity: re-packing with the current layout gives the same bodies as overlay v2's own slot writer
    cur = LAYOUTS[0]
    for msgs in work.values():
        for m in msgs[:50]:
            assert cur.unpack(cur.pack(m), [k for k, _ in m]) == [v for _, v in m]

    print("=== 1. Bytes (message bodies; the 4-byte packet header is the same for all) ===\n")
    hdr = f"{'node layout':<40}{'dashboard':>12}{'rocket HUD':>12}{'BHT logs':>12}"
    print(hdr)
    base = None
    for L in LAYOUTS:
        row = []
        for name, msgs in work.items():
            row.append(sum(L.bytes_for(m) for m in msgs))
        row.append(sum(math.ceil(b / L.N) * L.N // 8 for b in bht_bits))
        if base is None:
            base = row
            print(f"{L.name:<40}" + "".join(f"{r:>10,} B" for r in row))
        else:
            print(f"{L.name:<40}" + "".join(f"{r / b:>11.2f}x" for r, b in zip(row, base)))
    print("\n(x = size compared with current BH; below 1.00x = smaller)")

    print("\n=== 2. What fits in ONE node ===\n")
    print(f"{'node layout':<40}{'31 base':>9}{'Vector Ray':>12}{'screen step':>16}{'1,024':>8}{'29 BHB':>10}")
    print(f"{'':<40}{'primitives':>9}{'dx, dy':>12}{'(1920x1080)':>16}{'groups':>8}{'opcodes':>10}")
    for L in LAYOUTS:
        m = L.limits()
        print(f"{L.name:<40}{m['primitives']:>9}{m['vector']:>12}{m['coord']:>16}{m['groups']:>8}{m['opcodes']:>10}")
    print("\n(current BH splits BUBBLE as 7-bit X, 8-bit Y = 15 x 4 px steps; the table gives the extra bit to X)")

    print("\n=== 3. Damage from ONE flipped bit, if nothing checks the packet (dashboard, 3,000 flips) ===\n")
    print(f"{'node layout':<40}{'flips that broke':>18}{'wrong values':>15}")
    print(f"{'':<40}{'a value':>18}{'per flip':>15}")
    for L in LAYOUTS:
        hit = wrong = 0
        msgs = work["dashboard"]
        for _ in range(3000):
            m = msgs[rng.randrange(1, len(msgs))]
            bits = L.pack(m)
            k = rng.randrange(len(bits))
            bits[k] ^= 1
            got = L.unpack(bits, [kd for kd, _ in m])
            w = sum(g != v for g, (_, v) in zip(got, m))
            wrong += w
            hit += w > 0
        print(f"{L.name:<40}{hit / 30:>17.1f}%{wrong / 3000:>15.2f}")

    print("\n=== 4. Same test with the CRC-16 BH already puts on every packet ===\n")
    msgs = work["dashboard"]
    for label, nflip in (("1 flipped bit", 1), ("2 flipped bits", 2), ("burst of 20 random bits", 20)):
        caught = 0
        for _ in range(20000):
            m = msgs[rng.randrange(1, len(msgs))]
            bits = cur.pack(m)
            body = bytes(int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8))
            crc = binascii.crc_hqx(body, 0xFFFF)
            arr = bytearray(body)
            if nflip == 20:
                start = rng.randrange(max(1, len(arr) * 8 - 20))
                for b in range(start, min(start + 20, len(arr) * 8)):
                    if rng.random() < 0.5:
                        arr[b // 8] ^= 1 << (7 - b % 8)
            else:
                for b in rng.sample(range(len(arr) * 8), nflip):
                    arr[b // 8] ^= 1 << (7 - b % 8)
            caught += binascii.crc_hqx(bytes(arr), 0xFFFF) != crc or bytes(arr) == body
        print(f"  {label:<26} caught {caught / 200:.3f}% of 20,000 -> receiver freezes and resyncs instead of showing it")
    print("  (CRC-16 always catches 1-2 flipped bits and bursts up to 16 bits; bigger damage slips through")
    print("   about 1 time in 65,536, so the core rule needs CRC + sequence numbers + freeze/resync together)")

    print("\n=== 5. 'Number mode': each packet picks 5-bit or 3-bit slots ===\n")
    small = LAYOUTS[1]
    for name, msgs in work.items():
        a = sum(cur.bytes_for(m) for m in msgs)
        flag = sum(min(cur.bytes_for(m), small.bytes_for(m)) for m in msgs)
        node = sum(min(cur.bytes_for(m), small.bytes_for(m) + 2) for m in msgs)
        print(f"  {name:<11} switch = 1 bit in the packet header: {flag / a:.2f}x    "
              f"switch = a 2-byte Tilde node: {node / a:.2f}x")
    print("  (commands keep 5-bit slots, so all 31 primitives still fit)")

if __name__ == "__main__":
    main()
