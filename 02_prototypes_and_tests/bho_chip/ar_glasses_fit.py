#!/usr/bin/env python3
"""
ar_glasses_fit.py - does BHO fit smart glasses?

Same moon-base telemetry as the tiny-chip test (6 readings + clock, 10 updates a second, 60 s,
with the oxygen leak). Glasses get their pictures from a phone over Bluetooth Low Energy (BLE),
so what matters is how many bytes and how many BLE packets each update needs.

Ways to get one update onto the glasses:
  bitmap (Even G1 style)   the phone draws the screen and sends a 1-bit 576 x 136 picture
                           (Even's demo app: 194 picture bytes per BLE packet)
  Lua text commands        (Brilliant Frame style) one frame.display.text(...) per changed number,
                           then frame.display.show(); "changed only" is the best case
  JSON                     {"O2":20.9,...} with the changed readings only
  BHO                      the real update packets from stream.bin (CRC) and secure4.bin (sealed +
                           hidden with BHK), decoded on the glasses' own chip

BLE packets are counted two ways: 20 bytes of payload (the BLE default, ATT MTU 23) and 244 bytes
(a raised MTU of 247). Fewer packets = less radio time = longer battery and less lag.
Also draws bho_glasses_view.png: the HUD at 576 x 136, one colour, like a G1 lens.
Run: python3 ar_glasses_fit.py   (needs stream.bin and secure4.bin from make_stream.py / make_attack.py)
"""
import json
import math
import struct

import numpy as np
from PIL import Image

from make_stream import CHANNELS, FONT, telemetry

def read_packets(path):
    out = []
    with open(path, "rb") as f:
        data = f.read()
    i = 0
    while i < len(data):
        t, n = struct.unpack_from("<HH", data, i)
        out.append(data[i + 4:i + 4 + n])
        i += 4 + n
    return out

def fmt(c, v):
    dec = CHANNELS[c][1]
    return f"{v / 10 ** dec:.{dec}f}" if dec else str(int(v))

LAYOUT = [(8, 8), (200, 8), (392, 8), (8, 72), (200, 72), (392, 72)]   # HUD spots for the 6 readings

def lua_update(prev, vals, changed_only=True):
    cmds = []
    for c in range(6):
        if changed_only and prev is not None and prev[c] == vals[c]:
            continue
        x, y = LAYOUT[c]
        cmds.append(f"frame.display.text('{fmt(c, vals[c])}',{x + 100},{y + 20})")
    clock = int(vals[6])
    if prev is None or not changed_only or prev[6] != vals[6]:
        cmds.append(f"frame.display.text('{clock // 3600:02d}:{clock // 60 % 60:02d}:{clock % 60:02d}',480,120)")
    cmds.append("frame.display.show()")
    return [c.encode() for c in cmds]                       # each Lua string is its own BLE message

def json_update(prev, vals):
    names = ["O2", "CO2", "P", "T", "BATT", "PWR", "CLK"]
    d = {names[c]: (vals[c] / 10 ** CHANNELS[c][1] if CHANNELS[c][1] else int(vals[c]))
         for c in range(7) if prev is None or prev[c] != vals[c]}
    return json.dumps(d, separators=(",", ":")).encode()

def packets(nbytes, payload):
    return math.ceil(nbytes / payload) if nbytes else 0

def main():
    vals = telemetry()
    bho = read_packets("stream.bin")
    sealed = read_packets("secure4.bin")
    n = len(vals)
    bitmap = 576 * 136 // 8                                   # 9,792 bytes, 1 bit per pixel

    rows = {"bitmap (G1 style, whole 1-bit screen)": ([bitmap] * n, [math.ceil(bitmap / 194)] * n, None),
            "Lua text, every number every time": ([], [], None),
            "Lua text, changed numbers only": ([], [], None),
            "JSON, changed readings only": ([], [], None),
            "BHO (CRC)": ([len(p) for p in bho], None, None),
            "BHO sealed + hidden (BHK)": ([len(p) for p in sealed], None, None)}
    prev = None
    lua_all, lua_chg, js = [], [], []
    for t in range(n):
        lua_all.append(lua_update(prev, vals[t], changed_only=False))
        lua_chg.append(lua_update(prev, vals[t]))
        js.append(json_update(prev, vals[t]))
        prev = vals[t]

    print(f"Moon-base HUD on smart glasses: {n} updates (10 a second for 60 s)\n")
    print(f"{'way':<42}{'bytes/update':>13}{'BLE pkts @20B':>15}{'BLE pkts @244B':>16}{'vs BHO sealed':>15}")
    sealed_avg = np.mean(rows["BHO sealed + hidden (BHK)"][0])
    results = []
    for label in rows:
        if label.startswith("bitmap"):
            b = [bitmap] * n
            p20 = [packets(bitmap, 20)] * n
            p244 = [math.ceil(bitmap / 194)] * n              # Even's demo uses 194-byte picture packets
        elif label.startswith("Lua text, every"):
            b = [sum(len(c) for c in u) for u in lua_all]
            p20 = [sum(packets(len(c), 20) for c in u) for u in lua_all]
            p244 = [sum(packets(len(c), 244) for c in u) for u in lua_all]
        elif label.startswith("Lua text, changed"):
            b = [sum(len(c) for c in u) for u in lua_chg]
            p20 = [sum(packets(len(c), 20) for c in u) for u in lua_chg]
            p244 = [sum(packets(len(c), 244) for c in u) for u in lua_chg]
        elif label.startswith("JSON"):
            b = [len(u) for u in js]
            p20 = [packets(len(u), 20) for u in js]
            p244 = [packets(len(u), 244) for u in js]
        else:
            b = rows[label][0]
            p20 = [packets(x, 20) for x in b]
            p244 = [packets(x, 244) for x in b]
        avg = np.mean(b)
        results.append((label, avg, np.mean(p20), np.mean(p244)))
        print(f"{label:<42}{avg:>13.1f}{np.mean(p20):>15.2f}{np.mean(p244):>16.2f}{avg / sealed_avg:>14.1f}x")
    print("\n(bitmap at 244B column uses Even's real 194-byte picture packets; BHO packets always fit one BLE packet"
          f" at 244 B; at 20 B, {100 * np.mean([len(p) <= 20 for p in sealed]):.0f}% of sealed updates fit in one)")

    # what it looks like on a G1-sized lens: 576 x 136, one colour (green)
    img = np.zeros((136, 576), np.uint8)
    def text(s, x, y, sc):
        for ch in s:
            g = FONT.get(ch, FONT[" "])
            for r, bits in enumerate(g):
                for cbit in range(5):
                    if bits >> (4 - cbit) & 1:
                        img[y + r * sc:y + (r + 1) * sc, x + cbit * sc:x + (cbit + 1) * sc] = 255
            x += 6 * sc
    t = 360                                                    # during the leak
    v = vals[t]
    for c in range(6):
        x, y = LAYOUT[c]
        text(CHANNELS[c][0], x, y, 2)
        text(fmt(c, v[c]), x, y + 22, 4)
    if v[0] < 195:
        text("LOW", 112, 38, 2)                               # alarm tag next to the oxygen number
    clock = int(v[6])
    text(f"{clock // 3600:02d}:{clock // 60 % 60:02d}:{clock % 60:02d}", 520, 126, 1)
    rgb = np.zeros((136, 576, 3), np.uint8)
    rgb[..., 1] = img
    Image.fromarray(rgb).resize((1152, 272), Image.NEAREST).save("bho_glasses_view.png")
    print("\nbho_glasses_view.png: the HUD at 576 x 136 in one colour (shown 2x), during the leak")

if __name__ == "__main__":
    main()
