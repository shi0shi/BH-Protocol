#!/usr/bin/env python3
"""
bhg_v2_bench.py - the section IV benchmark challenge, measured.

PART 1  No coordinate tax. The quadtree is sent in implicit Z-order scan:
        each tree step costs 1 "split?" bit, and each leaf costs one 2-byte
        STACK node whose three 5-bit slots hold R, G, B (RGB555).
        Zero BUBBLE positions. The stream is decoded back to prove it works.
PART 2  Soft 2D Gaussian splats. Same bytes, but the decoder draws every leaf
        as a feathered blob that blends into its neighbors, and the encoder
        tunes each leaf's color for that soft drawing.
PART 3  "Morse code" trick: the same streams squeezed by a standard entropy
        coder (lzma).
PART 4  Layer persistence vs real H.264: a ball moving over a detailed
        background for 2 s at 60 fps. x264 vs BHG layers (background sent once
        as a JPEG inside an envelope + ball as a cached shape + motion nodes).

Quality = PSNR in dB (higher = closer to the original; ~35+ looks good).
Needs: numpy pillow scipy scikit-image, and ffmpeg with libx264 for part 4.
Run:   python3 bhg_v2_bench.py
"""
import io
import lzma
import os
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

TOP = 5                                     # 32x32 top blocks
ZORDER = ((0, 0), (0, 1), (1, 0), (1, 1))   # TL, TR, BL, BR

def photo():
    from skimage import data
    return data.astronaut()

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - np.clip(np.rint(b), 0, 255)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)

def jpeg_curve(img):
    pts = []
    for q in range(1, 101):
        for ss in (0, 2):
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, "JPEG", quality=q, subsampling=ss)
            dec = np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
            pts.append((len(buf.getvalue()), psnr(img, dec), buf.getvalue()))
    return pts

def jpeg_for(target_db, curve):
    ok = [(b, p, data) for b, p, data in curve if p >= target_db]
    return min(ok) if ok else None

# ---------------------------------------------------------------------------
# Quadtree leaves (same rule as before: split while the block isn't flat enough)
# ---------------------------------------------------------------------------
def leaf_levels(img, max_rms):
    H, W, _ = img.shape
    active = np.ones((H >> TOP, W >> TOP), bool)
    leaf, means = {}, {}
    for level in range(TOP, -1, -1):
        s = 1 << level
        v = img.reshape(H // s, s, W // s, s, 3)
        mean = v.mean(axis=(1, 3))
        rms = np.sqrt(((v - mean[:, None, :, None, :]) ** 2).mean(axis=(1, 3, 4)))
        lf = active & ((rms <= max_rms) | (level == 0))
        leaf[level], means[level] = lf, mean
        active = np.repeat(np.repeat(active & ~lf, 2, 0), 2, 1)
    return leaf, means

def q555(c):
    return np.clip(np.rint(np.asarray(c) * 31 / 255), 0, 31).astype(int)

# ---------------------------------------------------------------------------
# PART 1: implicit Z-order stream (no coordinates)
#   [W 2B][H 2B][number of split bits 4B][split bits][2-byte leaf nodes...]
# ---------------------------------------------------------------------------
def encode_implicit(img_shape, leaf, colors):
    H, W, _ = img_shape
    bits, nodes = [], bytearray()

    def rec(level, by, bx):
        is_leaf = level == 0 or leaf[level][by, bx]
        if level > 0:
            bits.append(0 if is_leaf else 1)
        if is_leaf:
            r, g, b = q555(colors[level][by, bx])
            nodes.extend(struct.pack(">H", (r << 10) | (g << 5) | b))   # bit 15 = 0: STACK
            return
        for dy, dx in ZORDER:
            rec(level - 1, by * 2 + dy, bx * 2 + dx)

    for by in range(H >> TOP):
        for bx in range(W >> TOP):
            rec(TOP, by, bx)
    packed = np.packbits(np.array(bits, np.uint8)).tobytes()
    return struct.pack(">HHI", W, H, len(bits)) + packed + bytes(nodes)

def decode_implicit(stream):
    """Returns per-level leaf masks and colors, rebuilt only from the stream."""
    W, H, nbits = struct.unpack(">HHI", stream[:8])
    nb = (nbits + 7) // 8
    bits = np.unpackbits(np.frombuffer(stream[8:8 + nb], np.uint8))[:nbits]
    nodes = np.frombuffer(stream[8 + nb:], ">u2")
    leaf = {l: np.zeros((H >> l, W >> l), bool) for l in range(TOP + 1)}
    cols = {l: np.zeros((H >> l, W >> l, 3)) for l in range(TOP + 1)}
    bi = ni = 0

    def rec(level, by, bx):
        nonlocal bi, ni
        split = False
        if level > 0:
            split = bool(bits[bi]); bi += 1
        if not split:
            n = int(nodes[ni]); ni += 1
            leaf[level][by, bx] = True
            cols[level][by, bx] = np.array([(n >> 10) & 31, (n >> 5) & 31, n & 31]) * 255 / 31
            return
        for dy, dx in ZORDER:
            rec(level - 1, by * 2 + dy, bx * 2 + dx)

    for by in range(H >> TOP):
        for bx in range(W >> TOP):
            rec(TOP, by, bx)
    assert ni == len(nodes) and bi == nbits
    return (H, W), leaf, cols

def render_hard(shape, leaf, cols):
    H, W = shape
    out = np.zeros((H, W, 3))
    for l in range(TOP + 1):
        s = 1 << l
        m = np.repeat(np.repeat(leaf[l], s, 0), s, 1)
        c = np.repeat(np.repeat(cols[l], s, 0), s, 1)
        out[m] = c[m]
    return out

# ---------------------------------------------------------------------------
# PART 2: soft Gaussian splats (feathered blocks that blend)
# ---------------------------------------------------------------------------
def render_splat(shape, leaf, cols, k):
    H, W = shape
    num, den = np.zeros((H, W, 3)), np.zeros((H, W))
    for l in range(TOP + 1):
        if not leaf[l].any():
            continue
        s = 1 << l
        m = np.repeat(np.repeat(leaf[l], s, 0), s, 1).astype(float)
        c = np.repeat(np.repeat(cols[l], s, 0), s, 1) * m[..., None]
        sig = k * s
        den += gaussian_filter(m, sig, mode="nearest")
        for ch in range(3):
            num[..., ch] += gaussian_filter(c[..., ch], sig, mode="nearest")
    return num / np.maximum(den, 1e-9)[..., None]

def refine_for_splats(img, shape, leaf, cols, k, iters=6):
    """Encoder-side: nudge each leaf's color so the SOFT drawing matches best."""
    H, W = shape
    cols = {l: q555(c) * 255 / 31 for l, c in cols.items()}
    for _ in range(iters):
        resid = img - render_splat(shape, leaf, cols, k)
        for l in range(TOP + 1):
            s = 1 << l
            r = resid.reshape(H // s, s, W // s, s, 3).mean(axis=(1, 3))
            upd = np.clip(cols[l] + r, 0, 255)
            cols[l] = np.where(leaf[l][..., None], q555(upd) * 255 / 31, cols[l])
    return cols

# ---------------------------------------------------------------------------
# PART 4: layer persistence vs x264
# ---------------------------------------------------------------------------
N_FRAMES, FPS, R_BALL = 120, 60, 24
CELL_X, CELL_Y = 512 // 128, 512 // 256        # BUBBLE grid on a 512x512 screen

def ball_path():
    pts = []
    for t in range(N_FRAMES):
        x = 60 + t * 3.3
        y = 256 + 150 * np.sin(t / 14)
        pts.append((int(round(x / CELL_X)) * CELL_X, int(round(y / CELL_Y)) * CELL_Y))
    return pts                                   # snapped to the BUBBLE grid (fair to BHG)

def draw_ball(img, x, y):
    im = Image.fromarray(img)
    ImageDraw.Draw(im).ellipse([x - R_BALL, y - R_BALL, x + R_BALL, y + R_BALL], fill=(255, 51, 0))
    return np.array(im)

def x264(frames, crf):
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "v.264")
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "512x512", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
               "-crf", str(crf), "-pix_fmt", "yuv420p", "-f", "h264", out]
        subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)
        size = os.path.getsize(out)
        probe = subprocess.run(["ffprobe", "-loglevel", "error", "-select_streams", "v",
                                "-show_entries", "frame=pkt_size,pict_type", "-of", "csv=p=0", out],
                               capture_output=True, text=True, check=True).stdout.split()
        sizes = [(int(r.split(",")[0]), r.split(",")[1]) for r in probe if "," in r]
        dec = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", out, "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        dec = np.frombuffer(dec, np.uint8).reshape(-1, 512, 512, 3)
    db = np.mean([psnr(f, g) for f, g in zip(frames, dec)])
    i_bytes = sum(s for s, t in sizes if t == "I")
    return size, i_bytes, db

# ---------------------------------------------------------------------------
def main():
    img_u8 = photo()
    img = img_u8.astype(np.float64)
    shape = img.shape[:2]
    curve = jpeg_curve(img_u8)

    # choose the splat softness once, on a mid setting
    leaf, means = leaf_levels(img, 8)
    best_k = max((0.25, 0.35, 0.5, 0.7), key=lambda k: psnr(
        img_u8, render_splat(shape, leaf, refine_for_splats(img, shape, leaf, means, k, 3), k)))

    print(f"=== Astronaut photo 512x512 (raw 786,432 B) — splat softness k={best_k} ===")
    print(f"{'detail':>6}{'leaves':>8}{'bytes':>9}{'+lzma':>8} | {'hard dB':>7}{'JPEG@same':>10}{'ratio':>7}"
          f" | {'splat dB':>8}{'JPEG@same':>10}{'ratio':>7}{'ratio+lzma':>11}")
    for t in (4, 8, 12, 16, 24):
        leaf, means = leaf_levels(img, t)
        n_leaves = sum(int(leaf[l].sum()) for l in leaf)
        # hard squares: send block averages
        s_hard = encode_implicit(img.shape, leaf, means)
        sh, lf, cl = decode_implicit(s_hard)
        db_hard = psnr(img_u8, render_hard(sh, lf, cl))
        # soft splats: same tree, colors tuned for soft drawing
        cols = refine_for_splats(img, shape, leaf, means, best_k)
        s_spl = encode_implicit(img.shape, leaf, cols)
        sh, lf, cl = decode_implicit(s_spl)
        db_spl = psnr(img_u8, render_splat(sh, lf, cl, best_k))
        z = len(lzma.compress(s_spl, preset=9 | lzma.PRESET_EXTREME))
        jh, js = jpeg_for(db_hard, curve), jpeg_for(db_spl, curve)
        fmt = lambda j, n: (f"{j[0]:>10,}{n / j[0]:>6.1f}x") if j else f"{'never':>10}{'':>7}"
        print(f"{t:>6}{n_leaves:>8,}{len(s_spl):>9,}{z:>8,} | {db_hard:>7.1f}{fmt(jh, len(s_hard))}"
              f" | {db_spl:>8.1f}{fmt(js, len(s_spl))}{(f'{z / js[0]:.1f}x' if js else ''):>11}")

    print(f"\n=== Layer persistence: ball moving over the photo, {N_FRAMES} frames @ {FPS} fps ===")
    bg = img_u8
    path = ball_path()
    frames = [draw_ball(bg, x, y) for x, y in path]
    bg_curve = jpeg_curve(bg)
    # BHG per frame: frame header 8 B (marker+seq+len+CRC) + OBJ select 2 B + move 2 B
    motion = N_FRAMES * (8 + 4)
    sprite_def = 6 + 2 + 2 + 2 + 2                 # palette color + OBJ + CIRCLE + 2 BUBBLEs
    print(f"{'x264 crf':>9}{'x264 bytes':>11}{'(I-frame)':>10}{'(other 119)':>12}{'x264 dB':>8} |"
          f"{'BHG bytes':>10}{'(bg JPEG)':>10}{'(ball+motion)':>14}{'BHG dB':>7}{'x264/BHG':>9}")
    for crf in (18, 23, 28):
        size, i_bytes, db = x264(frames, crf)
        j = jpeg_for(db, bg_curve)
        jpg = Image.open(io.BytesIO(j[2])).convert("RGB")
        bhg_frames = [draw_ball(np.array(jpg), x, y) for x, y in path]
        bhg_db = np.mean([psnr(f, g) for f, g in zip(frames, bhg_frames)])
        bhg = 6 + j[0] + sprite_def + motion       # envelope header + background + ball + motion
        print(f"{crf:>9}{size:>11,}{i_bytes:>10,}{size - i_bytes:>12,}{db:>8.1f} |"
              f"{bhg:>10,}{j[0]:>10,}{sprite_def + motion:>14,}{bhg_db:>7.1f}{size / bhg:>8.1f}x")
    print("note: BHG was TOLD which pixels are ball and which are background. x264 had to work it out.")

if __name__ == "__main__":
    main()
