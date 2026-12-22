#!/usr/bin/env python3
"""
bhg_encoder_bench.py - prototype BHG encoder + honest benchmark

PART A - still frame -> BHG nodes
  Splits the frame into flat-colored squares (a "quadtree"): big squares where
  the picture is flat, small squares where there is detail. Each square becomes
      BUBBLE(macro X,Y) [+ BUBBLE(micro X,Y) if needed] + STACK[Square(5), SizeCode, Luma]
  Base colors go out once in 6-byte Hex Envelopes. Each square picks one base
  color plus a 0-31 brightness, the way the BHG spec describes.
  The stream is then DECODED back into a picture, so encoder and decoder are
  proven to agree (round trip).

PART B - two frames -> Collider Boxes + Vector Ray candidates
  Finds which 16x16 tiles changed, groups touching tiles into boxes, then
  checks each changed tile: did its content just slide from nearby in the
  last frame? If yes, a motion command is enough. If not, new pixels needed.

PART C - benchmark
  Compares BHG bytes and picture quality against JPEG and PNG on
  (1) a real photo (NASA astronaut, bundled with scikit-image) and
  (2) a flat-color "telemetry dashboard" screen.
  Quality = PSNR in dB. Higher = closer to the original. ~35+ dB looks good.

Usage:
  pip install numpy pillow scipy scikit-image
  python3 bhg_encoder_bench.py              # built-in tests
  python3 bhg_encoder_bench.py photo.png    # also test your own image
"""
import io
import struct
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

# ---------------------------------------------------------------------------
# 16-bit node packers (same bit layout as the Python/C++ prototypes)
# ---------------------------------------------------------------------------
def pack_stack(s1, s2, s3):
    return struct.pack(">H", ((s1 & 0x1F) << 10) | ((s2 & 0x1F) << 5) | (s3 & 0x1F))

def pack_bubble(x, y):
    return struct.pack(">H", (1 << 15) | ((x & 0x7F) << 8) | (y & 0xFF))

def pack_envelope(r, g, b, a=255):
    return pack_stack(1, 2, 0) + bytes((int(r), int(g), int(b), int(a)))

SQUARE = 5
GRID_X, GRID_Y = 128, 256      # macro BUBBLE grid (7-bit X, 8-bit Y)
MICRO_X, MICRO_Y = 128, 256    # micro BUBBLE sub-grid inside one macro cell


# ---------------------------------------------------------------------------
# Screen pixel <-> (macro, micro) BUBBLE coordinates
# ---------------------------------------------------------------------------
def to_grid(p, total, grid, micro_n):
    cell = total / grid
    macro = min(int(p / cell), grid - 1)
    micro = int(round((p - macro * cell) * micro_n / cell))
    return macro, min(micro, micro_n - 1)

def from_grid(macro, micro, total, grid, micro_n):
    cell = total / grid
    return int(round(macro * cell + micro * cell / micro_n))

def check_grid_roundtrip(W, H):
    for p in range(W):
        assert from_grid(*to_grid(p, W, GRID_X, MICRO_X), W, GRID_X, MICRO_X) == p
    for p in range(H):
        assert from_grid(*to_grid(p, H, GRID_Y, MICRO_Y), H, GRID_Y, MICRO_Y) == p


# ---------------------------------------------------------------------------
# PART A: quadtree + color fitting + node stream
# ---------------------------------------------------------------------------
def quadtree(img, max_rms, top_level=5):
    """Leaves of a quadtree over img (H x W x 3 float).
    A square is kept whole if its RMS color error vs its own average is
    <= max_rms; otherwise it splits into 4. Returns x, y, level, mean_rgb."""
    H, W, _ = img.shape
    s0 = 1 << top_level
    assert H % s0 == 0 and W % s0 == 0, "frame size must be a multiple of 32"
    active = np.ones((H // s0, W // s0), bool)
    out_x, out_y, out_l, out_m = [], [], [], []
    for level in range(top_level, -1, -1):
        s = 1 << level
        v = img.reshape(H // s, s, W // s, s, 3)
        mean = v.mean(axis=(1, 3))
        rms = np.sqrt(((v - mean[:, None, :, None, :]) ** 2).mean(axis=(1, 3, 4)))
        leaf = active & ((rms <= max_rms) | (level == 0))
        ys, xs = np.nonzero(leaf)
        out_x.append(xs * s); out_y.append(ys * s)
        out_l.append(np.full(len(xs), level)); out_m.append(mean[leaf])
        active = np.repeat(np.repeat(active & ~leaf, 2, 0), 2, 1)
    return (np.concatenate(out_x), np.concatenate(out_y),
            np.concatenate(out_l), np.concatenate(out_m))

def make_palette(img_u8, n_colors):
    q = Image.fromarray(img_u8).quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
    pal = np.array(q.getpalette()[: 3 * n_colors], np.float32).reshape(-1, 3)
    return pal

def fit_base_and_luma(means, palette, chunk=40000):
    """For each square: best (base color, 0-31 brightness) so base*luma/31 ~ mean."""
    norm = (palette ** 2).sum(1) + 1e-6
    bases, lumas = [], []
    for i in range(0, len(means), chunk):
        m = means[i:i + chunk].astype(np.float32)
        luma = np.clip(np.rint(31 * (m @ palette.T) / norm), 0, 31)
        approx = palette[None] * (luma[..., None] / 31)
        err = ((approx - m[:, None]) ** 2).sum(-1)
        best = err.argmin(1)
        bases.append(best); lumas.append(luma[np.arange(len(best)), best])
    return np.concatenate(bases), np.concatenate(lumas).astype(int)

def encode_frame(img_u8, max_rms, n_colors=256, palette=None, region=None):
    """Frame (or region of a frame) -> BHG byte stream.
    region = (x0, y0, x1, y1) in screen pixels; positions stay screen-absolute."""
    H, W, _ = img_u8.shape
    x0, y0, x1, y1 = region or (0, 0, W, H)
    sub = img_u8[y0:y1, x0:x1].astype(np.float32)
    top = 5
    while (sub.shape[0] % (1 << top)) or (sub.shape[1] % (1 << top)):
        top -= 1
    xs, ys, lv, means = quadtree(sub, max_rms, top)
    xs, ys = xs + x0, ys + y0
    if palette is None:
        palette = make_palette(img_u8, n_colors)
    base, luma = fit_base_and_luma(means, palette)
    order = np.lexsort((xs, ys, base))          # group squares by base color
    out, current = bytearray(), -1
    for i in order:
        if base[i] != current:
            current = base[i]
            out += pack_envelope(*palette[current])
        mx, ux = to_grid(xs[i], W, GRID_X, MICRO_X)
        my, uy = to_grid(ys[i], H, GRID_Y, MICRO_Y)
        out += pack_bubble(mx, my)
        if ux or uy:                              # micro BUBBLE only when needed
            out += pack_bubble(ux, uy)
        out += pack_stack(SQUARE, int(lv[i]), int(luma[i]))
    return bytes(out), (xs, ys, lv, means)

def decode_stream(stream, W, H, canvas=None):
    """Parse a BHG byte stream and paint it. Proves the encoder output is valid."""
    out = np.zeros((H, W, 3), np.float32) if canvas is None else canvas
    color = np.array([255, 255, 255], np.float32)
    pos, i = [], 0
    while i < len(stream):
        (node,) = struct.unpack_from(">H", stream, i)
        i += 2
        if node >> 15:
            pos.append(((node >> 8) & 0x7F, node & 0xFF))
            continue
        s1, s2, s3 = (node >> 10) & 31, (node >> 5) & 31, node & 31
        if (s1, s2) == (1, 2):
            color = np.array(list(stream[i:i + 3]), np.float32)
            i += 4
        elif s1 == SQUARE:
            (mx, my) = pos[0]
            (ux, uy) = pos[1] if len(pos) > 1 else (0, 0)
            pos.clear()
            px = from_grid(mx, ux, W, GRID_X, MICRO_X)
            py = from_grid(my, uy, H, GRID_Y, MICRO_Y)
            s = 1 << s2
            out[py:py + s, px:px + s] = color * (s3 / 31)
    return out

def paint_exact(xs, ys, lv, means, W, H):
    out = np.zeros((H, W, 3), np.float32)
    for x, y, l, m in zip(xs, ys, lv, means):
        s = 1 << int(l)
        out[y:y + s, x:x + s] = m
    return out

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - np.clip(np.rint(b), 0, 255)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


# ---------------------------------------------------------------------------
# JPEG / PNG reference points
# ---------------------------------------------------------------------------
def jpeg_curve(img_u8):
    pts = []
    for q in range(1, 101):
        for ss in (0, 2):                         # 4:4:4 and 4:2:0 color
            buf = io.BytesIO()
            Image.fromarray(img_u8).save(buf, "JPEG", quality=q, subsampling=ss)
            dec = np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
            pts.append((len(buf.getvalue()), psnr(img_u8, dec)))
    return pts

def jpeg_bytes_for(target_db, curve):
    ok = [b for b, p in curve if p >= target_db]
    return min(ok) if ok else None

def png_bytes(img_u8):
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, "PNG", optimize=True)
    return len(buf.getvalue())


# ---------------------------------------------------------------------------
# Test frames
# ---------------------------------------------------------------------------
def dashboard(t=0, W=640, H=512):
    """Flat-color telemetry screen: panels, text readouts, an orbit dot."""
    im = Image.new("RGB", (W, H), (16, 24, 36))
    d = ImageDraw.Draw(im)
    for (x, y, w, h) in [(16, 16, 296, 224), (328, 16, 296, 224), (16, 256, 608, 240)]:
        d.rectangle([x, y, x + w, y + h], fill=(28, 40, 58), outline=(0, 255, 136))
    d.text((28, 28), "SIGNAL  -84 dBm   LINK OK", fill=(230, 230, 230))
    d.text((28, 48), f"T+ 00:{12 + t:02d}:07   PKT {4096 + 37 * t}", fill=(230, 230, 230))
    for k in range(6):
        d.rectangle([40 + k * 44, 200 - k * 18, 70 + k * 44, 228], fill=(0, 160, 255))
    d.ellipse([400, 50, 560, 210], outline=(120, 140, 160), width=2)
    ang = 0.6 + 0.08 * t
    cx, cy = 480 + 80 * np.cos(ang), 130 + 80 * np.sin(ang)
    d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(255, 51, 0))
    d.line([(40, 470), (160, 330), (300, 420), (450, 300), (600, 380)],
           fill=(255, 200, 0), width=3)
    return np.array(im)

def photo():
    from skimage import data
    return data.astronaut()                     # 512 x 512 real photo


# ---------------------------------------------------------------------------
# PART B: collider boxes + motion search
# ---------------------------------------------------------------------------
def find_colliders(prev, cur, tile=16, thresh=10):
    diff = np.abs(cur.astype(np.int16) - prev.astype(np.int16)).max(axis=2)
    H, W = diff.shape
    th, tw = H // tile, W // tile
    dirty = diff[:th * tile, :tw * tile].reshape(th, tile, tw, tile).max(axis=(1, 3)) > thresh
    labels, _ = ndimage.label(dirty)
    boxes = [(s[1].start * tile, s[0].start * tile, s[1].stop * tile, s[0].stop * tile)
             for s in ndimage.find_objects(labels)]
    return boxes, dirty

def tile_moved_from(prev, cur, tx, ty, tile=16, search=15, tol=2.0):
    """Block matching: did this tile's content come from nearby in the last frame?"""
    H, W, _ = cur.shape
    block = cur[ty:ty + tile, tx:tx + tile].astype(np.float32)
    best = (None, 1e9)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            sx, sy = tx + dx, ty + dy
            if sx < 0 or sy < 0 or sx + tile > W or sy + tile > H or (dx == 0 and dy == 0):
                continue
            err = np.abs(prev[sy:sy + tile, sx:sx + tile] - block).mean()
            if err < best[1]:
                best = ((dx, dy), err)
    return best if best[1] <= tol else (None, best[1])


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------
def bench_still(name, img, thresholds=(2, 4, 8, 16, 24)):
    H, W, _ = img.shape
    check_grid_roundtrip(W, H)
    curve = jpeg_curve(img)
    print(f"\n=== {name}: {W}x{H}  raw={W * H * 3:,} B  PNG(lossless)={png_bytes(img):,} B ===")
    print(f"{'detail':>6} {'squares':>8} {'BHG bytes':>10} {'BHG dB':>7} "
          f"{'JPEG bytes @same dB':>20} {'BHG/JPEG':>9} {'floor 2B/sq':>12} {'floor dB':>8} {'floor/JPEG':>10}")
    for t in thresholds:
        t0 = time.perf_counter()
        stream, (xs, ys, lv, means) = encode_frame(img, t)
        enc_ms = (time.perf_counter() - t0) * 1000
        rec = decode_stream(stream, W, H)
        db = psnr(img, rec)
        floor_db = psnr(img, paint_exact(xs, ys, lv, means, W, H))
        jb = jpeg_bytes_for(db, curve)
        ratio = f"{len(stream) / jb:.1f}x" if jb else "n/a"
        fj = jpeg_bytes_for(floor_db, curve)
        fratio = f"{2 * len(xs) / fj:.1f}x" if fj else "n/a"
        print(f"{t:>6} {len(xs):>8,} {len(stream):>10,} {db:>7.1f} "
              f"{(f'{jb:,}' if jb else 'never'):>20} {ratio:>9} "
              f"{2 * len(xs):>12,} {floor_db:>8.1f} {fratio:>10}   (encode {enc_ms:.0f} ms)")

def bench_motion():
    prev, cur = dashboard(0), dashboard(1)
    H, W, _ = cur.shape
    boxes, dirty = find_colliders(prev, cur)
    pal = make_palette(prev, 256)
    moves, repaint, update = 0, [], bytearray()
    canvas = prev.astype(np.float32).copy()
    for ty, tx in zip(*np.nonzero(dirty)):
        x, y = tx * 16, ty * 16
        mv, _ = tile_moved_from(prev, cur, x, y)
        if mv:
            # move = macro BUBBLE(tile) + STACK[VectorRay(7), dx+16, dy+16] = 4 bytes
            moves += 1
            mx, _ = to_grid(x, W, GRID_X, MICRO_X)
            my, _ = to_grid(y, H, GRID_Y, MICRO_Y)
            update += pack_bubble(mx, my) + pack_stack(7, mv[0] + 16, mv[1] + 16)
            dx, dy = mv
            canvas[y:y + 16, x:x + 16] = prev[y + dy:y + dy + 16, x + dx:x + dx + 16]
        else:
            repaint.append((x, y, x + 16, y + 16))
    for r in repaint:
        s, _ = encode_frame(cur, 4, palette=pal, region=r)
        update += s
        decode_stream(s, W, H, canvas)
    full, _ = encode_frame(cur, 4, palette=pal)
    print(f"\n=== Motion: dashboard frame 0 -> frame 1 (dot moves, readouts tick) ===")
    print(f"collider boxes: {len(boxes)}  dirty 16x16 tiles: {int(dirty.sum())} of {dirty.size}")
    print(f"tiles that are pure moves (Vector Ray candidates): {moves}   need new pixels: {len(repaint)}")
    print(f"update bytes: {len(update):,}   vs full re-send of frame: {len(full):,}")
    print(f"receiver's rebuilt frame 1 vs true frame 1: {psnr(cur, canvas):.1f} dB")

    # Speed of the change-detection step at 1080p (the part that must run every frame)
    big0 = np.array(Image.fromarray(prev).resize((1920, 1088), Image.NEAREST))
    big1 = np.array(Image.fromarray(cur).resize((1920, 1088), Image.NEAREST))
    t0 = time.perf_counter()
    for _ in range(20):
        find_colliders(big0, big1)
    print(f"1080p change detection (numpy): {(time.perf_counter() - t0) / 20 * 1000:.1f} ms/frame "
          f"(60 Hz budget = 16.7 ms)")

def bench_scene_cut():
    img = photo()
    stream, _ = encode_frame(img, 8)
    print(f"\n=== Scene cut: dashboard -> photo in one frame ===")
    print(f"burst for that single frame: {len(stream):,} B  "
          f"= {len(stream) * 8 * 60 / 1e6:.0f} Mbit/s if it kept happening at 60 Hz "
          f"(512x512 only; 1080p is ~8x the area)")

if __name__ == "__main__":
    bench_still("Real photo (astronaut)", photo())
    bench_still("Flat-color dashboard", dashboard(0))
    bench_motion()
    bench_scene_cut()
    if len(sys.argv) > 1:
        im = np.array(Image.open(sys.argv[1]).convert("RGB"))
        im = im[: im.shape[0] // 32 * 32, : im.shape[1] // 32 * 32]
        bench_still(sys.argv[1], im)
