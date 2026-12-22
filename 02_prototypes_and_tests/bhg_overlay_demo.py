#!/usr/bin/env python3
"""
bhg_overlay_demo.py - video + BHG telemetry overlay vs. burning the HUD into the video.

THE SETUP
  Camera feed : a rocket-launch photo panned like a camera (slow and fast
                motion), with sensor grain, 5 s at 30 fps, 640x512.
  Telemetry   : a live HUD - altitude, speed, mission clock, signal, a trend
                chart, a reticle and a flashing alarm - updating every frame.
                Panels are see-through (the transparency / opacity idea).

  A) BURNED IN : HUD drawn into the pixels, then everything through H.264 (x264).
  B) BHG       : clean video through the same H.264 settings; the HUD goes
                 separately as BHG commands (bhg_ui_encoder.py) and the
                 receiver draws it on top.

Each is run at three link qualities (x264 CRF 23 = good, 30 = poor,
37 = terrible) and scored on total bytes and on how exact the HUD's text and
lines arrive.

Needs: bhg_ui_encoder.py in the same folder, numpy pillow scikit-image, ffmpeg with libx264.
Run:   python3 bhg_overlay_demo.py
"""
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bhg_ui_encoder import Encoder, Receiver

W, H, FPS, N = 640, 512, 30, 150
CELL_X, CELL_Y = W // 128, H // 256            # BUBBLE grid: 5 x 2 px per cell
FONT = ImageFont.load_default(size=16)
PAL = [(0, 0, 0), (8, 12, 20), (0, 255, 136), (235, 235, 235), (255, 200, 0), (255, 60, 40)]
TRANSLUCENT = 2                                # rect style 2 = see-through fill (opacity ~55%)

# ---------------------------------------------------------------------------
# Camera feed
# ---------------------------------------------------------------------------
def camera_frames(fast=False, seed=1):
    from skimage import data
    src = np.array(Image.fromarray(data.rocket()).resize((1024, 683), Image.LANCZOS)).astype(np.float32)
    rng = np.random.default_rng(seed)
    frames = []
    for t in range(N):
        if fast:                                # quick pan + handheld shake
            fx = (np.sin(t / 9) * 0.5 + 0.5) * (1024 - W)
            fy = (np.cos(t / 7) * 0.5 + 0.5) * (683 - H)
            fx += rng.normal(0, 6); fy += rng.normal(0, 6)
        else:                                   # slow steady pan
            fx = t / (N - 1) * (1024 - W)
            fy = t / (N - 1) * (683 - H) * 0.6
        x0 = int(np.clip(fx, 0, 1024 - W)); y0 = int(np.clip(fy, 0, 683 - H))
        f = src[y0:y0 + H, x0:x0 + W] + rng.normal(0, 2.0, (H, W, 3))   # sensor grain
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames

# ---------------------------------------------------------------------------
# Telemetry -> HUD scene (positions in BUBBLE grid cells)
# ---------------------------------------------------------------------------
def hud_scene(t, hist):
    alt = 120 + 9.5 * t + 0.35 * t * t                       # metres
    vel = 9.5 + 0.7 * t                                       # m/s (per frame scale)
    secs = 83.4 + t / FPS
    hist.append(int(np.clip(alt / 12000 * 255, 0, 255)))
    del hist[:-118]
    R = lambda **k: {"kind": "rect", "layer": 0, "style": TRANSLUCENT, **k}
    T_ = lambda **k: {"kind": "text", "layer": 1, **k}
    S = {
        1: R(color=1, x=2, y=4, w=56, h=44),                  # top-left panel
        2: T_(color=2, x=4, y=7, text=f"ALT {alt:9,.0f} m"),
        3: T_(color=2, x=4, y=17, text=f"VEL {vel * 30:7,.1f} m/s"),
        4: T_(color=3, x=4, y=27, text=f"T+ 00:{int(secs) // 60:02d}:{secs % 60:04.1f}"),
        5: T_(color=3, x=4, y=37, text="SIG -84 dBm  LINK OK" if t < 100 else "SIG -97 dBm  LINK LOW"),
        6: R(color=1, x=2, y=196, w=124, h=56),               # bottom chart panel
        7: {"kind": "chart", "layer": 1, "color": 4, "x": 4, "y": 200, "w": 118, "h": 48,
            "samples": list(hist), "count": t + 1},
        8: {"kind": "circle", "layer": 1, "color": 2, "style": 1, "x": 64, "y": 128, "r": 6},
        9: {"kind": "rect", "layer": 1, "color": 2, "style": 0, "x": 52, "y": 127, "w": 8, "h": 1},
        10: {"kind": "rect", "layer": 1, "color": 2, "style": 0, "x": 68, "y": 127, "w": 8, "h": 1},
    }
    if 60 <= t < 90 and (t // 5) % 2 == 0:                   # flashing alarm (create / delete)
        S[11] = T_(color=5, x=96, y=7, text="MAX Q")
    return S

def draw_hud(objs, pal):
    """Receiver-side drawing of the overlay on a transparent layer."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for oid, o in sorted(objs.items(), key=lambda kv: (kv[1]["layer"], kv[0])):
        c = tuple(int(v) for v in pal[o["color"]])
        x, y = o["x"] * CELL_X, o["y"] * CELL_Y
        k = o["kind"]
        if k == "rect":
            box = [x, y, x + o["w"] * CELL_X - 1, y + o["h"] * CELL_Y - 1]
            if o["style"] == TRANSLUCENT:
                d.rectangle(box, fill=c + (140,), outline=(0, 255, 136, 255))
            elif o["style"] == 1:
                d.rectangle(box, outline=c + (255,))
            else:
                d.rectangle(box, fill=c + (255,))
        elif k == "circle":
            r = o["r"] * CELL_X
            d.ellipse([x - r, y - r, x + r, y + r], outline=c + (255,), width=2)
        elif k == "text":
            d.text((x, y), o["text"], fill=c + (255,), font=FONT, stroke_width=1, stroke_fill=(0, 0, 0, 255))
        elif k == "chart":
            hh = o["h"] * CELL_Y - 1
            pts = [(x + i * CELL_X, y + hh - s * hh // 255) for i, s in enumerate(o["samples"])]
            if len(pts) > 1:
                d.line(pts, fill=c + (255,), width=2)
    return im

def composite(frame, hud):
    out = Image.alpha_composite(Image.fromarray(frame).convert("RGBA"), hud)
    return np.array(out.convert("RGB"))

# ---------------------------------------------------------------------------
# x264
# ---------------------------------------------------------------------------
def x264(frames, crf):
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "v.264")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                        "-crf", str(crf), "-pix_fmt", "yuv420p", "-f", "h264", out],
                       input=b"".join(f.tobytes() for f in frames), check=True)
        size = os.path.getsize(out)
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", out, "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return size, list(np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3))

def psnr(a, b, mask=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = d[mask].mean() if mask is not None else d.mean()
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)

# ---------------------------------------------------------------------------
def main():
    # 1. telemetry: HUD scenes, BHG overlay stream, receiver check
    hist, scenes = [], []
    for t in range(N):
        scenes.append(hud_scene(t, hist))
    enc, rx = Encoder(PAL), Receiver()
    overlay_bytes, huds = 0, []
    for t, sc in enumerate(scenes):
        pkt = enc.encode(sc, keyframe=(t == 0))
        overlay_bytes += len(pkt)
        rx.receive(pkt)
        truth = draw_hud(sc, PAL)
        got = draw_hud(rx.objs, rx.pal)
        assert np.array_equal(np.array(truth), np.array(got)), f"overlay mismatch at frame {t}"
        huds.append(truth)
    text_mask = [np.array(h)[..., 3] == 255 for h in huds]     # solid HUD pixels: text, lines, chart
    print(f"BHG overlay: {overlay_bytes:,} B for {N} frames = {overlay_bytes / N:.0f} B/frame "
          f"= {overlay_bytes * 8 * FPS / N / 1000:.1f} kbit/s; receiver HUD matched exactly on every frame\n")

    print(f"{'motion':<6}{'CRF':>5} | {'burned-in':>10}{'HUD dB':>8}{'frame dB':>9} | "
          f"{'video':>9}{'+overlay':>9}{'total':>9}{'HUD dB':>8}{'frame dB':>9} | {'size B/A':>8}")
    crops = {}
    for fast in (False, True):
        cam = camera_frames(fast)
        burned = [composite(f, h) for f, h in zip(cam, huds)]
        for crf in (23, 30, 37):
            a_size, a_dec = x264(burned, crf)
            v_size, v_dec = x264(cam, crf)
            b_dec = [composite(f, h) for f, h in zip(v_dec, huds)]
            a_hud = np.mean([psnr(t, d, m) for t, d, m in zip(burned, a_dec, text_mask)])
            b_hud = np.mean([psnr(t, d, m) for t, d, m in zip(burned, b_dec, text_mask)])
            a_all = np.mean([psnr(t, d) for t, d in zip(burned, a_dec)])
            b_all = np.mean([psnr(t, d) for t, d in zip(burned, b_dec)])
            total = v_size + overlay_bytes
            hud_b = "exact" if np.isinf(b_hud) else f"{b_hud:.1f}"
            print(f"{('fast' if fast else 'slow'):<6}{crf:>5} | {a_size:>10,}{a_hud:>8.1f}{a_all:>9.1f} | "
                  f"{v_size:>9,}{overlay_bytes:>9,}{total:>9,}{hud_b:>8}{b_all:>9.1f} | {total / a_size:>7.2f}x",
                  flush=True)
            if not fast:
                crops[crf] = (burned[75], a_dec[75], b_dec[75])
        print()
    print("HUD dB = accuracy of the HUD's solid pixels (text, lines, chart); 'exact' = pixel-perfect")
    print("size B/A = (clean video + BHG overlay) / (burned-in video)")
    save_crops(crops)

def save_crops(crops, path="bhg_overlay_hud.png"):
    """Top-left HUD panel, frame 75, slow pan: original vs burned-in vs BHG overlay."""
    y0, y1, x0, x1 = 4, 100, 6, 300
    sc = 2
    cw, ch = (x1 - x0) * sc, (y1 - y0) * sc
    rows = [23, 37]
    pad, lab = 8, 26
    canvas = Image.new("RGB", (3 * cw + 4 * pad, len(rows) * (ch + lab) + (len(rows) + 1) * pad), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    for r, crf in enumerate(rows):
        imgs = crops[crf]
        titles = ["Original", f"Burned in, H.264 CRF {crf}", f"BHG overlay, H.264 CRF {crf}"]
        for c, (im, title) in enumerate(zip(imgs, titles)):
            x = pad + c * (cw + pad)
            y = pad + r * (ch + lab + pad)
            d.text((x, y + 2), title, fill=(20, 20, 20), font=ImageFont.load_default(size=18))
            crop = Image.fromarray(im[y0:y1, x0:x1]).resize((cw, ch), Image.NEAREST)
            canvas.paste(crop, (x, y + lab))
    canvas.save(path)
    print(f"saved {path}")

if __name__ == "__main__":
    main()
