#!/usr/bin/env python3
"""
bhv_test.py - checking the BHV (video) ideas from the Gemini notes.

Part A  "game" clip where the sender KNOWS the layers: one background picture + one
        sprite that moves, spins, zooms and fades (uncovering the background).
        BHV sends each picture once (BHI codec) + 4 nodes (8 bytes) per frame.
Part B  real footage where the layers are NOT known:
          vtest     fixed camera, people walking (best case for a background plane)
          megamind  animated movie clip with camera cuts (hard case)
        BHV prototype. For every 16x16 block, pick one guess:
          copy    same spot in the last frame
          vector  last frame shifted by a Vector Ray (dx, dy), -15..+15 px
          back    the background plane (Plane 0) - for uncovered background
          fresh   nothing to copy (new things, scene cuts)
        Then the BHI (v5) codec sends the "leftover" = what the guess got wrong.
Part C  the fast motion detector (8x smaller thumbnail diff): speed and what it misses.

Everything is compared with H.264 (x264, 4:4:4, tuned for PSNR) at the same quality.
Run: python3 bhv_test.py a | b | c      (b takes about 30 minutes)
"""
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

import bhg_v7_photo as V
from bhg_v3_photo import Coder, Model, to_ycc, to_rgb
from bhg_v5_photo import size_at

BASE = dict(V.CFG, WEDGE=False)          # plain v5 = the BHI codec
BS, R = 16, 15                           # block size, Vector Ray range (+-15 px)
DATA = "footage/ocv/samples/data"
MODES = ("copy", "vector", "back", "fresh")
MODE_BITS = (1, 10, 2, 3)                # rough cost, used only to choose a guess

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def load_clip(path, vf, start=0, n=None, every=1):
    W, H = [int(v) for v in subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", path]).decode().strip().split(",")]
    sel = f"select='gte(n\\,{start})*not(mod(n-{start}\\,{every}))',"
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-vf", sel + vf, "-vsync", "0"]
                                  + (["-frames:v", str(n)] if n else []) + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    w, h = [int(v) for v in vf.split("crop=")[1].split(":")[:2]] if "crop=" in vf else \
           [int(v) for v in vf.split("scale=")[1].split(":")[:2]]
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)

def clip_psnr(orig, rec):
    mse = np.mean([(o.astype(np.float64) - r) ** 2 for o, r in zip(orig, rec)])
    return 10 * np.log10(255 ** 2 / mse)

def x264_curve(frames, fps, crfs=range(6, 46, 3), pix="yuv444p"):
    """(bytes, PSNR) points for x264 on the whole clip."""
    n, H, W, _ = frames.shape
    pts = []
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "o.264")
        for crf in crfs:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-tune", "psnr",
                            "-crf", str(crf), "-g", "9999", "-pix_fmt", pix, "-f", "h264", out],
                           input=frames.tobytes(), check=True)
            dec = subprocess.check_output(["ffmpeg", "-v", "error", "-i", out, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            dec = np.frombuffer(dec, np.uint8).reshape(n, H, W, 3).astype(np.float64)
            pts.append((os.path.getsize(out), clip_psnr(frames, dec)))
    return pts

def bhi(img_u8, T):
    """Code one picture with BHI (v5). Returns bytes and the decoded picture (RGB)."""
    s, d = V.encode(img_u8, T, BASE)
    return len(s), np.clip(np.rint(to_rgb(d)), 0, 255)

# ---------------------------------------------------------------------------
# Part A - known layers
# ---------------------------------------------------------------------------
def part_a():
    ims = V.images()
    bg = cv2.resize(ims["hubble"], (384, 384), interpolation=cv2.INTER_AREA)[48:336]
    spr = cv2.resize(ims["cat"][30:222, 130:322], (96, 96), interpolation=cv2.INTER_AREA)
    yy, xx = np.indices((96, 96))
    mask = np.clip(46.5 - np.hypot(yy - 47.5, xx - 47.5), 0, 1).astype(np.float32)   # a circle primitive
    H, W, N, fps = 288, 384, 100, 30
    params = []
    for t in range(N):                       # all values on the grid the nodes can carry
        x = np.round((30 + 3.2 * t) * 16) / 16
        y = np.round((144 + 50 * np.sin(2 * np.pi * t / 60)) * 16) / 16
        ang = np.round(3 * t / (360 / 256)) * (360 / 256)
        sc = np.round((1 + 0.6 * t / (N - 1)) * 128) / 128
        a = np.round((1.0 if t < 60 else 1 - 0.65 * (t - 60) / 39) * 255) / 255
        params.append((x, y, ang, sc, a))

    def render(bgi, spi):
        out = []
        for x, y, ang, sc, a in params:
            M = cv2.getRotationMatrix2D((47.5, 47.5), ang, sc)
            M[:, 2] += (x - 47.5, y - 47.5)
            s = cv2.warpAffine(spi.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
            m = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_LINEAR)[..., None] * a
            out.append(np.clip(np.rint(bgi * (1 - m) + s * m), 0, 255))
        return np.array(out)

    frames = render(bg.astype(np.float64), spr).astype(np.uint8)
    cv2.imwrite("bhv_game_clip.png", cv2.cvtColor(np.hstack([frames[0], frames[50], frames[99]]), cv2.COLOR_RGB2BGR))
    print("Part A - 'game' clip, 100 frames, 384x288, 30 fps. Sprite moves, spins, zooms, fades.\n")
    curve = x264_curve(frames, fps)
    print(f"{'T':>4} | {'BHV bytes':>10}{'dB':>7} | {'x264 at same dB':>16} | {'BHV / x264':>10}")
    for T in (4, 8, 14):
        b1, bgd = bhi(bg, T)
        b2, spd = bhi(spr, T)
        total = b1 + b2 + 2 + N * 8           # 2 = circle mask node; 8 = x, y, angle+zoom, fade nodes
        db = clip_psnr(frames, render(bgd, spd))
        ref = size_at(db, curve)
        print(f"{T:>4} | {total:>10,}{db:>7.2f} | {ref:>16,.0f} | {total / ref:>9.2f}x", flush=True)

# ---------------------------------------------------------------------------
# Part B - real footage, BHV prototype
# ---------------------------------------------------------------------------
def motion_search(cur_y, prev_y):
    """Best Vector Ray (dx, dy) per 16x16 block, searched on the ORIGINAL frames."""
    H, W = cur_y.shape
    pad = np.pad(prev_y, R, mode="edge")
    best = np.full((H // BS, W // BS), np.inf)
    vec = np.zeros((H // BS, W // BS, 2), int)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            sh = pad[R + dy:R + dy + H, R + dx:R + dx + W]
            sad = np.abs(cur_y - sh).reshape(H // BS, BS, W // BS, BS).sum((1, 3))
            m = sad < best
            best[m] = sad[m]
            vec[m] = (dx, dy)
    return vec

def code_frame(coder, H, W, T, prevd, bgd, f=None, vecs=None, skip_k=0.0):
    """One frame, both directions (f given = encode, f None = decode).
    Returns the decoded frame and the guess used for each block."""
    enc = f is not None
    nby, nbx = H // BS, W // BS
    m_mode = [Model(4) for _ in range(5)]        # context = left block's guess
    m_v = Model(64)
    pad = np.pad(prevd, ((R, R), (R, R), (0, 0)), mode="edge") if prevd is not None else None
    P = np.empty((H, W, 3))
    modes = np.zeros((nby, nbx), int)
    vv = np.zeros((nby, nbx, 2), int)
    lam = T

    def cand(m, by, bx, d):
        ys, xs = by * BS, bx * BS
        if m == 0:
            return prevd[ys:ys + BS, xs:xs + BS]
        if m == 1:
            return pad[R + ys + d[1]:R + ys + d[1] + BS, R + xs + d[0]:R + xs + d[0] + BS]
        if m == 2:
            return bgd[ys:ys + BS, xs:xs + BS]
        return np.full((BS, BS, 3), 128.0)

    for by in range(nby):
        for bx in range(nbx):
            ctx = modes[by, bx - 1] if bx else 4
            if bx and modes[by, bx - 1] == 1:
                pv = vv[by, bx - 1]
            elif by and modes[by - 1, bx] == 1:
                pv = vv[by - 1, bx]
            else:
                pv = np.zeros(2, int)
            mode = d = None
            if enc:
                tgt = f[by * BS:(by + 1) * BS, bx * BS:(bx + 1) * BS]
                opts = [3] + ([0, 1] if prevd is not None else []) + ([2] if bgd is not None else [])
                best = None
                for m in opts:
                    dd = vecs[by, bx] if m == 1 else None
                    e = np.abs(tgt - cand(m, by, bx, dd))
                    J = e.sum() + 4 * np.maximum(e - 127, 0).sum() + lam * MODE_BITS[m]
                    if best is None or J < best[0]:
                        best = (J, m, dd)
                _, mode, d = best
            mode = coder.symbol(m_mode[ctx], mode)
            if mode == 1:
                d = np.array([coder.integer(m_v, None if not enc else int(d[k] - pv[k])) + pv[k] for k in (0, 1)])
                vv[by, bx] = d
            modes[by, bx] = mode
            P[by * BS:(by + 1) * BS, bx * BS:(bx + 1) * BS] = cand(mode, by, bx, d)

    # the leftover (what the guesses got wrong), sent with the BHI codec
    if enc:
        res = np.clip(np.rint(f - P + 128), 0, 255)
        if skip_k:                               # SKIP: guess is good enough -> send no leftover there
            err = np.sqrt(((f - P) ** 2).reshape(nby, BS, nbx, BS, 3).mean((1, 3, 4)))
            ok = np.repeat(np.repeat(err < skip_k * T, BS, 0), BS, 1)
            res[ok] = 128
        ycc = to_ycc(res)
        plan = V.plan_tree(res, ycc, BASE["TREE"] * T, BASE["MIN_LEVEL"], False, 1.0)
        dec, leaves = V.run_codec(coder, H, W, T, BASE, ycc, plan)
    else:
        dec, leaves = V.run_codec(coder, H, W, T, BASE)
    out = V.post(dec, leaves, H, W, T, BASE)
    return np.clip(np.rint(P + to_rgb(out) - 128), 0, 255), modes

def bhv_clip(frames, vecs, T, bg=None, check=False, skip_k=0.0):
    N, H, W, _ = frames.shape
    total, bgd, prevd, recs = 0, None, None, []
    counts = np.zeros(4, int)
    if bg is not None:
        b, bgd = bhi(bg, T)
        total += b
    for t in range(N):
        c = Coder()
        rec, modes = code_frame(c, H, W, T, prevd, bgd, frames[t].astype(np.float64), vecs[t], skip_k)
        pkt = c.finish()
        if check and t < 3:
            d = Coder(np.unpackbits(np.frombuffer(pkt, np.uint8)))
            assert np.array_equal(code_frame(d, H, W, T, prevd, bgd)[0], rec), "round trip failed"
        total += len(pkt) + 2                    # +2 = frame header node
        counts += np.bincount(modes.ravel(), minlength=4)
        prevd = rec
        recs.append(rec)
    return total, clip_psnr(frames, recs), counts / counts.sum()

def part_b():
    clips = {
        "vtest": dict(path=f"{DATA}/vtest.avi", vf="scale=384:288", start=0, n=80, fps=10, bg=True),
        "megamind": dict(path=f"{DATA}/Megamind.avi", vf="scale=360:264,crop=352:256", start=40, n=96, fps=24, bg=False),
    }
    for name, cl in clips.items():
        t0 = time.time()
        frames = load_clip(cl["path"], cl["vf"], cl["start"], cl["n"])
        N, H, W, _ = frames.shape
        ys = [to_ycc(f.astype(np.float32))[..., 0] for f in frames]
        vecs = [None] + [motion_search(ys[t], ys[t - 1]) for t in range(1, N)]
        bg = None
        if cl["bg"]:                             # Plane 0 = the median of the whole clip (encoder sees it all)
            allf = load_clip(cl["path"], cl["vf"], 0, None, every=4)
            bg = np.median(allf, axis=0).astype(np.uint8)
            cv2.imwrite(f"bhv_{name}_background.png", cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
        curve = x264_curve(frames, cl["fps"])
        cap = x264_curve(frames, cl["fps"], crfs=[0])[0][1]
        secs = N / cl["fps"]
        print(f"\n=== {name}: {N} frames, {W}x{H}, {cl['fps']} fps ({secs:.1f} s)  "
              f"[x264 color-convert limit {cap:.1f} dB] ===")
        print(f"{'variant':<24}{'T':>4} | {'bytes':>9}{'kbit/s':>8}{'dB':>7} | {'x264 same dB':>12} | {'vs x264':>8} | "
              f"{'copy':>5}{'vector':>7}{'back':>5}{'fresh':>6}")
        if bg is not None:
            variants = [("first try (+ background)", bg, 0.0), ("+ skip blocks", bg, 1.0),
                        ("+ skip, NO background", None, 1.0)]
        else:
            variants = [("first try", None, 0.0), ("+ skip blocks", None, 1.0)]
        if ONLY:
            variants = [v for v in variants if ONLY in v[0]]
        for T in (6, 10, 16):
            for label, b, k in variants:
                total, db, frac = bhv_clip(frames, vecs, T, b, check=(T == 10), skip_k=k)
                ref = size_at(db, curve)
                rs = f"{total / ref:>7.2f}x" if ref else "    n/a "
                print(f"{label:<24}{T:>4} | {total:>9,}{total * 8 / secs / 1000:>8.0f}{db:>7.2f} | "
                      f"{(ref or 0):>12,.0f} | {rs} | " + "".join(f"{p * 100:>{w}.0f}%" for p, w in zip(frac, (4, 6, 4, 5))),
                      flush=True)
            if ONLY:
                continue
            # BHI alone on every frame (no video tricks), estimated from 8 frames
            idx = np.linspace(0, N - 1, 8).astype(int)
            res = [bhi(frames[i], T) for i in idx]
            per = np.mean([b for b, _ in res])
            db = clip_psnr(frames[idx], [d for _, d in res])
            ref = size_at(db, curve)
            print(f"{'BHI every frame (est.)':<24}{T:>4} | {per * N:>9,.0f}{per * N * 8 / secs / 1000:>8.0f}{db:>7.2f} | "
                  f"{(ref or 0):>12,.0f} | {per * N / ref:>7.2f}x |" if ref else "", flush=True)
        print(f"({time.time() - t0:.0f} s)")

# ---------------------------------------------------------------------------
# Part C - fast motion detector
# ---------------------------------------------------------------------------
def part_c():
    fr = load_clip(f"{DATA}/vtest.avi", "scale=1920:1440,crop=1920:1080", 100, 2)
    a, b = fr[0].copy(), fr[1].copy()
    # two small things that really change: a 3x3 "star" that moves, and one digit of HUD text
    a[200:203, 1500:1503] = 255
    b[200:203, 1504:1507] = 255
    star = np.zeros((1080, 1920), bool)
    star[200:203, 1500:1507] = True
    ta, tb = np.zeros((1080, 1920), np.uint8), np.zeros((1080, 1920), np.uint8)
    for img, txt in ((a, "ALT 1043"), (b, "ALT 1049"), (ta, "ALT 1043"), (tb, "ALT 1049")):
        cv2.putText(img, txt, (60, 1000), cv2.FONT_HERSHEY_PLAIN, 1.0, (255, 255, 255), 1)
    digit = ta != tb
    thr = 25

    def full(a, b):
        return (np.abs(a.astype(np.int16) - b).max(-1) > thr)

    def thumb_np(a, b):
        sa = a.reshape(135, 8, 240, 8, 3).mean((1, 3))
        sb = b.reshape(135, 8, 240, 8, 3).mean((1, 3))
        return np.abs(sa - sb).max(-1) > thr

    def thumb_cv(a, b):
        sa = cv2.resize(a, (240, 135), interpolation=cv2.INTER_AREA)
        sb = cv2.resize(b, (240, 135), interpolation=cv2.INTER_AREA)
        return cv2.absdiff(sa, sb).max(-1) > thr

    def maxpool_cv(a, b):
        d = cv2.absdiff(a, b).max(-1)
        return d.reshape(135, 8, 240, 8).max((1, 3)) > thr

    def thresh_then_shrink(a, b):     # mark changed pixels FIRST, then shrink (one pixel still counts)
        _, m = cv2.threshold(cv2.absdiff(a, b), thr, 255, cv2.THRESH_BINARY)
        return cv2.resize(m, (240, 135), interpolation=cv2.INTER_AREA).max(-1) > 0

    def hit(m, region):            # did the map flag any spot where the thing changed?
        if m.shape[0] == 135:
            region = region.reshape(135, 8, 240, 8).any((1, 3))
        return bool((m & region).any())

    print("Part C - motion detector on a 1920x1080 frame pair (vtest, upscaled)\n")
    print(f"{'method':<34}{'time':>8} | {'people':>7}{'3 px star':>11}{'one digit':>11}")
    for label, fn in (("full size, numpy", full), ("8x thumbnail (mean), numpy", thumb_np),
                      ("8x thumbnail (mean), OpenCV", thumb_cv), ("full diff -> 8x8 max, numpy", maxpool_cv),
                      ("mark pixels, then shrink, OpenCV", thresh_then_shrink)):
        fn(a, b)
        t0 = time.perf_counter()
        for _ in range(20):
            m = fn(a, b)
        ms = (time.perf_counter() - t0) / 20 * 1000
        people = int(m.sum()) if m.shape[0] == 135 else int(m.reshape(135, 8, 240, 8).any((1, 3)).sum())
        print(f"{label:<34}{ms:>6.1f}ms | {people:>7}{str(hit(m, star)):>11}{str(hit(m, digit)):>11}")
    print("\n'people' = number of 8x8 tiles flagged as moving. The star and digit columns say if the method saw them.")

ONLY = sys.argv[2] if len(sys.argv) > 2 else ""      # e.g. "skip" = run only those rows

if __name__ == "__main__":
    {"a": part_a, "b": part_b, "c": part_c}[sys.argv[1] if len(sys.argv) > 1 else "a"]()
