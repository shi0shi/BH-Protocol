#!/usr/bin/env python3
"""
bhg_ui_encoder.py - command-driven BHG encoder for a live telemetry dashboard

HOW IT WORKS
  The dashboard app describes its screen as objects (panels, text, bars, a
  moving dot, a strip chart). Every frame the encoder compares the new scene
  with its own copy of what the receiver already has (the "mirror"), and sends
  only the differences as 16-bit BHG nodes. There is no pixel analysis, which
  is why it easily runs faster than 60 Hz.

NODE LAYOUT (4-bit slots + 3 plane bits, from the new spec)
  STACK : [0][plane:3][S1:4][S2:4][S3:4]
  BUBBLE: [1][X:7][Y:8]   X,Y on the 128x256 grid (640x512 screen = 5x2 px cells)

OPCODES (S1).  * = proposed here, not in the spec yet
  1   Tilde/control  S2: 0*=frame marker  2=Envelope  3*=palette set  4*=delete
  2*  OBJ select     S2:S3 = 8-bit object id, plane bits = draw layer
  4   Circle         S2 = color index, S3 = style ; + BUBBLE center + BUBBLE(radius, 0)
  5   Square/rect    S2 = color index, S3 = style ; + BUBBLE pos + BUBBLE size
  6*  Text           S2 = color index             ; + BUBBLE pos + Envelope(ASCII)
  7   Vector Ray     S2 = dx, S3 = dy  (signed 4-bit: -8..+7 grid cells per tick)
  8*  Strip chart    S2 = color index             ; + BUBBLE pos + BUBBLE size
  9*  Sample         S2:S3 = 8-bit value appended to the selected chart
  A bare BUBBLE right after OBJ = jump the object to that position.

  Envelope = STACK[Tilde, 2, kind] then payload. kind 1 = 1 length byte + bytes.
  Palette  = STACK[Tilde, 3, index] + 4 bytes RGBA (sent once per keyframe).

FRAME PACKET
  [STACK frame marker, S3 bit0 = keyframe][seq 2B][payload length 2B][nodes][CRC-16 2B]
  The receiver checks the CRC and the sequence number. If a packet was lost
  it asks for a keyframe (full refresh) instead of drawing a wrong screen.

MOTION (Vector Ray, dead reckoning)
  Every tick the receiver moves each object by its velocity, unless a command
  for that object arrived this tick. The encoder runs the same rule on its
  mirror, so a moving object costs 0 bytes while its predicted path is right.

Run:  pip install numpy pillow scipy
      python3 bhg_ui_encoder.py
"""
import binascii
import copy
import io
import math
import struct
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

W_PX, H_PX = 640, 512
CELL_X, CELL_Y = W_PX // 128, H_PX // 256          # 5 x 2 px per grid cell
FONT = ImageFont.load_default()

PALETTE = [(16, 24, 36), (28, 40, 58), (0, 255, 136), (230, 230, 230),
           (0, 160, 255), (120, 140, 160), (255, 51, 0), (255, 200, 0)]

# ---------------------------------------------------------------------------
# Node packers
# ---------------------------------------------------------------------------
def stack(plane, s1, s2, s3):
    return struct.pack(">H", ((plane & 7) << 12) | ((s1 & 15) << 8) | ((s2 & 15) << 4) | (s3 & 15))

def bubble(x, y):
    assert 0 <= x < 128 and 0 <= y < 256, (x, y)
    return struct.pack(">H", (1 << 15) | (x << 8) | y)

def obj_sel(oid, layer):
    return stack(layer, 2, oid >> 4, oid & 15)

def env_bytes(data):
    assert len(data) < 256
    return stack(0, 1, 2, 1) + bytes((len(data),)) + data

def signed4(v):
    return v - 16 if v > 7 else v

STATIC_KEYS = {
    "rect": ("kind", "layer", "color", "style", "w", "h"),
    "circle": ("kind", "layer", "color", "style", "r"),
    "text": ("kind", "layer", "color"),
    "chart": ("kind", "layer", "color", "w", "h"),
}

# ---------------------------------------------------------------------------
# Rendering (shared by sender and receiver, so pixels can be compared exactly)
# ---------------------------------------------------------------------------
def render(objs, palette):
    im = Image.new("RGB", (W_PX, H_PX), palette[0])
    d = ImageDraw.Draw(im)
    for oid, o in sorted(objs.items(), key=lambda kv: (kv[1]["layer"], kv[0])):
        c = palette[o["color"]]
        x, y = o["x"] * CELL_X, o["y"] * CELL_Y
        k = o["kind"]
        if k == "rect":
            box = [x, y, x + o["w"] * CELL_X - 1, y + o["h"] * CELL_Y - 1]
            d.rectangle(box, fill=c) if o["style"] == 0 else d.rectangle(box, outline=c)
        elif k == "circle":
            r = o["r"] * CELL_X
            box = [x - r, y - r, x + r, y + r]
            d.ellipse(box, fill=c) if o["style"] == 0 else d.ellipse(box, outline=c, width=2)
        elif k == "text":
            d.text((x, y), o["text"], fill=c, font=FONT)
        elif k == "chart":
            h = o["h"] * CELL_Y - 1
            pts = [(x + i * CELL_X, y + h - s * h // 255) for i, s in enumerate(o["samples"])]
            if len(pts) > 1:
                d.line(pts, fill=c, width=2)
    return np.asarray(im)

# ---------------------------------------------------------------------------
# The "app": live telemetry -> scene objects (all positions in grid cells)
# ---------------------------------------------------------------------------
class Telemetry:
    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed)
        self.dbm, self.bars, self.samples, self.count = -84, [10, 18, 25, 30, 22, 15], [], 0

    def step(self, t):
        if t % 30 == 0:
            self.dbm = int(np.clip(self.dbm + self.rng.integers(-3, 4), -99, -60))
        if t % 10 == 0:
            self.bars = [int(np.clip(b + self.rng.integers(-3, 4), 2, 40)) for b in self.bars]
        if t % 2 == 0:
            v = 128 + 90 * math.sin(t / 25) + self.rng.normal(0, 12)
            self.samples = (self.samples + [int(np.clip(v, 0, 255))])[-116:]
            self.count += 1
        return {
            "dbm": self.dbm, "link": 300 <= t < 420, "clock": 727 + t // 60,
            "pkt": 4096 + 3 * t, "angle": round(0.6 + 0.02 * t, 4),
            **{f"bar{k}": b for k, b in enumerate(self.bars)},
            "sample": self.count,
        }

def build_scene(f, tele):
    R = lambda **kw: {"kind": "rect", "style": 0, "layer": 0, **kw}
    S = {
        1: R(color=1, x=3, y=8, w=59, h=112),  2: R(color=2, style=1, x=3, y=8, w=59, h=112),
        3: R(color=1, x=65, y=8, w=59, h=112), 4: R(color=2, style=1, x=65, y=8, w=59, h=112),
        5: R(color=1, x=3, y=128, w=122, h=120), 6: R(color=2, style=1, x=3, y=128, w=122, h=120),
    }
    link = "LINK LOW" if f["link"] else "LINK OK"
    clk = f["clock"]
    for oid, (y, txt) in {10: (14, f"SIGNAL {f['dbm']} dBm  {link}"),
                          11: (24, f"T+ {clk // 3600:02d}:{clk // 60 % 60:02d}:{clk % 60:02d}"),
                          12: (34, f"PKT {f['pkt']}")}.items():
        S[oid] = dict(kind="text", layer=1, color=3, x=5, y=y, text=txt)
    for k in range(6):
        h = f[f"bar{k}"]
        S[20 + k] = R(layer=1, color=4, x=8 + 9 * k, y=114 - h, w=6, h=h)
    S[30] = dict(kind="circle", layer=1, color=5, style=1, x=96, y=64, r=16)
    a = f["angle"]
    S[31] = dict(kind="circle", layer=2, color=6, style=0,
                 x=round(96 + 16 * math.cos(a)), y=round(64 + 40 * math.sin(a)), r=2)
    S[40] = dict(kind="chart", layer=1, color=7, x=6, y=140, w=116, h=100,
                 samples=list(tele.samples), count=tele.count)
    return S

# ---------------------------------------------------------------------------
# ENCODER: scene diff -> BHG nodes
# ---------------------------------------------------------------------------
class Encoder:
    def __init__(self, palette):
        self.pal, self.mirror, self.seq = palette, {}, 0
        self.motion = {"coast_0_bytes": 0, "vector_ray": 0, "jump": 0}

    def _define(self, out, oid, o):
        k = o["kind"]
        if k == "rect":
            out += stack(0, 5, o["color"], o["style"]) + bubble(o["x"], o["y"]) + bubble(o["w"], o["h"])
        elif k == "circle":
            out += stack(0, 4, o["color"], o["style"]) + bubble(o["x"], o["y"]) + bubble(o["r"], 0)
        elif k == "text":
            out += stack(0, 6, o["color"], 0) + bubble(o["x"], o["y"]) + env_bytes(o["text"].encode())
        elif k == "chart":
            out += stack(0, 8, o["color"], 0) + bubble(o["x"], o["y"]) + bubble(o["w"], o["h"])
            for s in o["samples"]:
                out += stack(0, 9, s >> 4, s & 15)
        m = copy.deepcopy(o)
        m["vx"] = m["vy"] = 0
        self.mirror[oid] = m

    def encode(self, scene, keyframe=False, refresh_ids=(), refresh_palette=()):
        """refresh_ids / refresh_palette: re-send these objects / colors in full even
        if unchanged (rolling "core resend", so a lost update heals itself)."""
        out, selected = bytearray(), [None]

        def select(oid, layer):
            if selected[0] != oid:
                out.extend(obj_sel(oid, layer))
                selected[0] = oid

        if keyframe:
            self.mirror = {}
            for i, (r, g, b) in enumerate(self.pal):
                out += stack(0, 1, 3, i) + bytes((r, g, b, 255))
        for i in refresh_palette:
            r, g, b = self.pal[i]
            out += stack(0, 1, 3, i) + bytes((r, g, b, 255))
        for oid in refresh_ids:
            self.mirror.pop(oid, None)
        for oid in [i for i in self.mirror if i not in scene]:
            select(oid, 0)
            out += stack(0, 1, 4, 0)
            del self.mirror[oid]

        for oid, o in scene.items():
            m = self.mirror.get(oid)
            if m is None or any(o[k] != m[k] for k in STATIC_KEYS[o["kind"]]):
                select(oid, o["layer"])
                self._define(out, oid, o)
                continue
            if o["kind"] == "text" and o["text"] != m["text"]:
                select(oid, o["layer"])
                out += env_bytes(o["text"].encode())
                m["text"] = o["text"]
            if o["kind"] == "chart" and o["count"] != m["count"]:
                select(oid, o["layer"])
                for s in o["samples"][-(o["count"] - m["count"]):]:
                    out += stack(0, 9, s >> 4, s & 15)
                m["samples"], m["count"] = list(o["samples"]), o["count"]
            # motion: dead reckoning on the mirror, same rule as the receiver
            px, py = m["x"] + m["vx"], m["y"] + m["vy"]
            if (o["x"], o["y"]) == (px, py):
                if m["vx"] or m["vy"]:
                    self.motion["coast_0_bytes"] += 1
                m["x"], m["y"] = px, py
                continue
            dx, dy = o["x"] - m["x"], o["y"] - m["y"]
            select(oid, o["layer"])
            if -8 <= dx <= 7 and -8 <= dy <= 7:
                out += stack(0, 7, dx & 15, dy & 15)
                m["vx"], m["vy"] = dx, dy
                self.motion["vector_ray"] += 1
            else:
                out += bubble(o["x"], o["y"])
                m["vx"] = m["vy"] = 0
                self.motion["jump"] += 1
            m["x"], m["y"] = o["x"], o["y"]

        self.seq = (self.seq + 1) & 0xFFFF
        body = stack(0, 1, 0, 1 if keyframe else 0) + struct.pack(">HH", self.seq, len(out)) + bytes(out)
        return body + struct.pack(">H", binascii.crc_hqx(body, 0xFFFF))

# ---------------------------------------------------------------------------
# RECEIVER: packets -> object state -> pixels
# ---------------------------------------------------------------------------
class Receiver:
    def __init__(self, recover=True):
        self.pal, self.objs = [(0, 0, 0)] * 16, {}
        self.expect, self.recover = None, recover
        self.want_keyframe, self.stale = False, False

    def receive(self, pkt):
        body, (crc,) = pkt[:-2], struct.unpack(">H", pkt[-2:])
        if binascii.crc_hqx(body, 0xFFFF) != crc:
            self.want_keyframe = self.stale = True
            return
        (marker,) = struct.unpack(">H", body[:2])
        assert (marker >> 8) & 15 == 1 and (marker >> 4) & 15 == 0, "not a frame marker"
        key = marker & 1
        seq, ln = struct.unpack(">HH", body[2:6])
        gap = self.expect is not None and seq != self.expect
        self.expect = (seq + 1) & 0xFFFF
        if self.recover and not key and (gap or self.stale):
            self.want_keyframe = self.stale = True     # keep showing last good frame
            return
        if key:
            self.objs, self.stale = {}, False
        self._apply(body[6:6 + ln])

    def _apply(self, p):
        i, sel, layer, touched = 0, None, 0, set()
        self.last_defined, self.last_pal = set(), set()   # what this packet fully (re)defined

        def node():
            nonlocal i
            (n,) = struct.unpack_from(">H", p, i)
            i += 2
            return n

        def xy(n):
            return (n >> 8) & 0x7F, n & 0xFF

        while i < len(p):
            n = node()
            if n >> 15:                                  # bare BUBBLE = jump
                o = self.objs.get(sel)
                if o is not None:                        # unknown object: skip safely
                    o["x"], o["y"] = xy(n)
                    o["vx"] = o["vy"] = 0
                    touched.add(sel)
                continue
            plane, s1, s2, s3 = (n >> 12) & 7, (n >> 8) & 15, (n >> 4) & 15, n & 15
            if s1 == 2:
                sel, layer = (s2 << 4) | s3, plane
            elif s1 == 1 and s2 == 3:
                self.pal[s3] = tuple(p[i:i + 3]); i += 4
                self.last_pal.add(s3)
            elif s1 == 1 and s2 == 4:
                self.objs.pop(sel, None)
            elif s1 == 1 and s2 == 2:
                ln = p[i]
                if sel in self.objs:
                    self.objs[sel]["text"] = bytes(p[i + 1:i + 1 + ln]).decode()
                i += 1 + ln
            elif s1 in (4, 5, 6, 8):
                x, y = xy(node())
                o = dict(layer=layer, color=s2, x=x, y=y, vx=0, vy=0)
                if s1 == 5:
                    w, h = xy(node()); o.update(kind="rect", style=s3, w=w, h=h)
                elif s1 == 4:
                    r, _ = xy(node()); o.update(kind="circle", style=s3, r=r)
                elif s1 == 6:
                    node(); ln = p[i]
                    o.update(kind="text", text=bytes(p[i + 1:i + 1 + ln]).decode()); i += 1 + ln
                elif s1 == 8:
                    w, h = xy(node()); o.update(kind="chart", w=w, h=h, samples=[])
                self.objs[sel] = o
                touched.add(sel)
                self.last_defined.add(sel)
            elif s1 == 7 and sel in self.objs:
                o = self.objs[sel]
                o["vx"], o["vy"] = signed4(s2), signed4(s3)
            elif s1 == 9 and sel in self.objs:
                o = self.objs[sel]
                o["samples"] = (o["samples"] + [(s2 << 4) | s3])[-o["w"]:]
        for oid, o in self.objs.items():                 # dead reckoning tick
            if oid not in touched:
                o["x"] += o["vx"]; o["y"] += o["vy"]

# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def png_size(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG", compress_level=9)
    return len(buf.getvalue())

def dirty_png_size(prev, cur, tile=16):
    diff = np.abs(cur.astype(np.int16) - prev.astype(np.int16)).max(axis=2)
    th, tw = H_PX // tile, W_PX // tile
    dirty = diff.reshape(th, tile, tw, tile).max(axis=(1, 3)) > 0
    labels, _ = ndimage.label(dirty)
    total = 0
    for s in ndimage.find_objects(labels):
        crop = cur[s[0].start * tile:s[0].stop * tile, s[1].start * tile:s[1].stop * tile]
        total += 8 + png_size(np.ascontiguousarray(crop))   # 8 B box header
    return total

# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate(frames=600, drop=(), recover=True, baselines=False):
    tele, enc, rx = Telemetry(), Encoder(PALETTE), Receiver(recover)
    need_key, prev_img, prev_f = True, None, None
    r = dict(bhg=[], key=[], png=[], dirty=[], raw=[], enc_us=[], bad_frames=[])
    for t in range(frames):
        f = tele.step(t)
        scene = build_scene(f, tele)
        t0 = time.perf_counter()
        pkt = enc.encode(scene, keyframe=need_key)
        r["enc_us"].append((time.perf_counter() - t0) * 1e6)
        (r["key"] if need_key else r["bhg"]).append(len(pkt))
        need_key = False
        if t not in drop:
            rx.receive(pkt)
        if rx.want_keyframe:                 # receiver's request reaches sender next frame
            need_key, rx.want_keyframe = True, False
        true_img = render(scene, PALETTE)
        if not np.array_equal(true_img, render(rx.objs, rx.pal)):
            r["bad_frames"].append(t)
        if baselines:
            r["png"].append(png_size(true_img))
            if prev_img is not None:
                r["dirty"].append(dirty_png_size(prev_img, true_img))
                changed = sum(f[k] != prev_f[k] for k in f)
                r["raw"].append(8 + 6 * changed)         # header + (2B field id + 4B value)
            prev_img, prev_f = true_img, f
    r["motion"] = enc.motion
    return r

def main():
    hz = 60
    r = simulate(baselines=True)
    kbps = lambda b: np.mean(b) * 8 * hz / 1000
    print(f"=== 600 frames (10 s at {hz} Hz) of live telemetry dashboard ===")
    print(f"receiver frames that did not match sender pixel-for-pixel: {len(r['bad_frames'])}")
    print(f"keyframe (full screen, once): {r['key'][0]:,} B")
    rows = [("BHG commands (this encoder)", r["bhg"]),
            ("raw telemetry values only", r["raw"]),
            ("PNG of changed regions only", r["dirty"]),
            ("full PNG every frame", r["png"])]
    print(f"{'method':<30}{'avg B/frame':>12}{'peak':>8}{'kbit/s':>9}{'vs BHG':>9}")
    base = np.mean(r["bhg"])
    for name, b in rows:
        print(f"{name:<30}{np.mean(b):>12.0f}{max(b):>8,}{kbps(b):>9.1f}{np.mean(b) / base:>8.1f}x")
    us = np.array(r["enc_us"][1:])
    print(f"encode time (Python): avg {us.mean():.0f} us, worst {us.max():.0f} us per frame "
          f"(60 Hz budget = 16,667 us)")
    print(f"moving dot: {r['motion']}")

    print("\n=== Packet loss: frame 200's packet is dropped ===")
    for recover in (True, False):
        r2 = simulate(drop={200}, recover=recover)
        bad = r2["bad_frames"]
        label = "with seq numbers + keyframe request" if recover else "no recovery (just keep decoding)"
        print(f"{label:<38} wrong frames: {len(bad):>3}  "
              f"{'(frames ' + str(bad[:6])[1:-1] + ')' if bad else ''}"
              f"{'  still wrong at the end' if bad and bad[-1] == 599 else ''}")

if __name__ == "__main__":
    main()
