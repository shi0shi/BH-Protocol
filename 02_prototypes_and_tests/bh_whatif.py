#!/usr/bin/env python3
"""
bh_whatif.py - two "what if" trials.

PART 1  "WRITTEN IN THE STARS": every grid point has a meaning.
        A shared library of 32,768 small picture pieces ("stars") lives on both sides.
        The picture is cut into blocks; each block is sent as:
          STACK node   brightness (10 bits) + strength (5 bits)      -> flat block: done
          BUBBLE node  which library piece (12 bits) + turn/flip (3 bits)
        The receiver rebuilds by looking pieces up ("tasting" each node): no maths per pixel
        beyond  brightness + strength x piece.
        Library learned ONLY from other pictures (never the test pictures). Grayscale.
        Compared with JPEG (grayscale) at the same quality, and timed.

PART 2  BURSTS: don't send what the receiver can already predict.
        People tracked from the event camera (bh_event_test.py). The receiver keeps moving
        each person along their last speed; the sender only speaks up when that guess is off
        by more than a tolerance, plus a tiny "still fresh" heartbeat every second.
Run: python3 bh_whatif.py
"""
import io
import time

import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans

import bhg_v7_photo as V
from bhv_test import load_clip, DATA

LIB, TURNS = 4096, 8                     # 4,096 pieces x 8 turns/flips = 32,768 "stars"
GAINS = np.r_[0.0, np.geomspace(3, 1400, 30)]   # 31 strength levels (0 = flat block)

def gray(img):
    f = img.astype(np.float64)
    return f[..., 0] / 4 + f[..., 1] / 2 + f[..., 2] / 4 if f.ndim == 3 else f

def psnr(a, b):
    mse = np.mean((a - np.clip(np.rint(b), 0, 255)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)

def blocks(img, B):
    H, W = img.shape
    H, W = H // B * B, W // B * B
    return img[:H, :W].reshape(H // B, B, W // B, B).transpose(0, 2, 1, 3).reshape(-1, B * B), (H, W)

def unblocks(bl, shape, B):
    H, W = shape
    return bl.reshape(H // B, W // B, B, B).transpose(0, 2, 1, 3).reshape(H, W)

def turns(lib, B):
    """All 8 rotations/flips of every piece -> (TURNS * LIB, B*B)."""
    sq = lib.reshape(-1, B, B)
    out = []
    for f in (False, True):
        s = sq[:, :, ::-1] if f else sq
        for r in range(4):
            out.append(np.rot90(s, r, axes=(1, 2)).reshape(len(lib), -1))
    return np.concatenate(out)            # index = turn * LIB + piece

# ---------------------------------------------------------------------------
# Library training (other pictures only)
# ---------------------------------------------------------------------------
def training_images():
    from skimage import data
    ims = []
    for n in ("camera", "moon", "page", "text", "coins", "brick", "grass", "gravel", "clock", "rocket"):
        try:
            ims.append(gray(getattr(data, n)()))
        except Exception:
            pass
    vt = load_clip(f"{DATA}/vtest.avi", "scale=768:576", 0, 400, every=50)
    mm = load_clip(f"{DATA}/Megamind.avi", "scale=720:528", 30, 240, every=30)
    ims += [gray(f) for f in vt] + [gray(f) for f in mm]
    return ims

def learn_library(B, seed=0):
    rng = np.random.default_rng(seed)
    pats = []
    for im in training_images():
        for oy in range(0, B, max(1, B // 2)):
            bl, _ = blocks(im[oy:, oy:], B)
            bl = bl - bl.mean(1, keepdims=True)
            n = np.linalg.norm(bl, axis=1)
            pats.append(bl[n > 2.0 * B] / n[n > 2.0 * B, None])
    P = np.concatenate(pats)
    P = P[rng.permutation(len(P))[:200_000]]
    km = MiniBatchKMeans(LIB, batch_size=8192, n_init=1, max_iter=30, random_state=seed).fit(P)
    lib = km.cluster_centers_
    return lib / np.linalg.norm(lib, axis=1, keepdims=True), len(P)

# ---------------------------------------------------------------------------
# Encode / decode
# ---------------------------------------------------------------------------
def encode(img, B, lib_all, flat_rms):
    """Returns a list of 16-bit nodes."""
    bl, shape = blocks(img, B)
    mean = bl.mean(1)
    ac = bl - mean[:, None]
    dots = ac @ lib_all.T                           # how well each star fits each block
    best = dots.argmax(1)
    g = dots[np.arange(len(bl)), best]
    gq = np.abs(np.log(np.maximum(g, 1e-9))[:, None] - np.log(GAINS[1:])[None]).argmin(1) + 1
    rms = np.sqrt((ac ** 2).mean(1))
    gq[(rms < flat_rms) | (g <= 0)] = 0
    mq = np.clip(np.rint(mean * 4), 0, 1023).astype(int)
    nodes = []
    for i in range(len(bl)):
        nodes.append((int(gq[i]) << 10) | int(mq[i]))           # STACK: 0 | strength 5 | brightness 10
        if gq[i]:
            nodes.append(0x8000 | int(best[i]))                  # BUBBLE: 1 | turn 3 | piece 12
    return nodes, shape

def decode(nodes, shape, B, lib_all):
    """Look every node up. Vectorised: brightness + strength x piece."""
    a = np.array(nodes, np.int64)
    is_b = a >> 15
    stack_pos = np.flatnonzero(is_b == 0)
    gq = (a[stack_pos] >> 10) & 31
    mean = (a[stack_pos] & 1023) / 4
    has = gq > 0
    piece = np.zeros(len(stack_pos), np.int64)
    piece[has] = a[stack_pos[has] + 1] & 0x7FFF
    out = mean[:, None] + (GAINS[gq] * has)[:, None] * lib_all[piece]
    return unblocks(out, shape, B)

def jpeg_curve(img_u8):
    pts = []
    for q in range(5, 101, 2):
        buf = io.BytesIO()
        Image.fromarray(img_u8).save(buf, "JPEG", quality=q)
        dec = np.array(Image.open(io.BytesIO(buf.getvalue())), np.float64)
        pts.append((len(buf.getvalue()), psnr(img_u8.astype(np.float64), dec), buf.getvalue()))
    return pts

def jpeg_at(db, pts):
    ok = sorted((b, p) for b, p, _ in pts)
    bs, ps = np.array([b for b, _ in ok]), np.array([p for _, p in ok])
    if db < ps.min():
        return None
    for k in range(1, len(ok)):
        if ps[k] >= db:
            t = (db - ps[k - 1]) / max(ps[k] - ps[k - 1], 1e-9)
            return float(np.exp(np.log(bs[k - 1]) + t * (np.log(bs[k]) - np.log(bs[k - 1]))))
    return None

def part1():
    ims = V.images()
    tests = {n: np.clip(np.rint(gray(ims[n])), 0, 255).astype(np.uint8) for n in ("astronaut", "coffee", "cat", "hubble")}
    print("=== PART 1: 'written in the stars' - a shared library of 32,768 picture pieces ===\n")
    for B in (8, 4):
        t0 = time.time()
        lib, n = learn_library(B)
        lib_all = turns(lib, B)
        print(f"{B}x{B} blocks: library learned from {n:,} pieces of 10 other pictures + 2 videos "
              f"({time.time() - t0:.0f} s)")
        print(f"  {'picture':<10}{'flat if <':>10}{'bytes':>8}{'bits/px':>9}{'quality':>9}{'JPEG, same quality':>21}")
        for name, im in tests.items():
            f = im.astype(np.float64)
            jp = jpeg_curve(im)
            for fr in ((2, 6) if B == 8 else (2, 5)):
                nodes, shape = encode(f, B, lib_all, fr)
                rec = decode(nodes, shape, B, lib_all)
                db = psnr(f[:shape[0], :shape[1]], rec)
                nb = 2 * len(nodes)
                jb = jpeg_at(db, jp)
                jtxt = f"{jb:,.0f} B ({nb / jb:.2f}x)" if jb else "below JPEG's range"
                print(f"  {name:<10}{fr:>10}{nb:>8,}{nb * 8 / im.size:>9.2f}{db:>8.1f}dB{jtxt:>21}")
        # speed: rebuild time vs JPEG decode, same picture
        im = tests["astronaut"]
        nodes, shape = encode(im.astype(np.float64), B, lib_all, 2)
        jbytes = [b for _, _, b in jpeg_curve(im)][len(jpeg_curve(im)) // 2]
        reps = 50
        t0 = time.perf_counter()
        for _ in range(reps):
            decode(nodes, shape, B, lib_all)
        tv = (time.perf_counter() - t0) / reps * 1000
        t0 = time.perf_counter()
        for _ in range(reps):
            np.array(Image.open(io.BytesIO(jbytes)))
        tj = (time.perf_counter() - t0) / reps * 1000
        print(f"  rebuild time, 512x512: library {tv:.2f} ms in Python vs JPEG {tj:.2f} ms in C (not a fair race; see PART 3)")
        print(f"  work per pixel: library = 1 table read + 1 multiply + 1 add; "
              f"JPEG = bit-by-bit Huffman reading + dequantize + 8x8 inverse DCT (~10 math steps)\n")

# ---------------------------------------------------------------------------
# PART 2: bursts
# ---------------------------------------------------------------------------
def part2():
    import bh_event_test as E
    from bhg_overlay_v2 import SlotW
    vt = load_clip(f"{DATA}/vtest.avi", "scale=384:288", 0, 80)
    Y = E.gray(vt)
    ev = E.make_events(Y, 10, 0.2, tres=1000)
    windows, _ = E.track(ev, *Y.shape[1:])
    dt = 0.1
    print("=== PART 2: bursts - only send when the receiver's guess is wrong ===\n")
    print(f"  {'rule':<38}{'kbit/s':>8}{'packets/s':>11}{'avg error':>11}{'worst':>8}")
    always = E.measurement_bytes(windows)
    print(f"  {'send everything, 10 times a second':<38}{always * 8 / 8 / 1000:>8.2f}{10:>11.1f}{'0 px':>11}{'0 px':>8}")
    for tol in (2, 4, 8):
        rx, total, packets, errs, since = {}, 0, 0, [], 0.0
        for objs in windows:
            for pid, s in rx.items():                     # receiver moves everyone along their last speed
                s[0] += s[2] * dt
                s[1] += s[3] * dt
            now = {pid: (x, y, vx, vy) for pid, x, y, vx, vy in objs}
            send = [pid for pid, (x, y, vx, vy) in now.items()
                    if pid not in rx or np.hypot(x - rx[pid][0], y - rx[pid][1]) > tol]
            gone = [pid for pid in rx if pid not in now]
            since += dt
            if send or gone or since >= 1.0:
                w = SlotW()
                w.ue(len(send))
                for pid in send:
                    x, y, vx, vy = now[pid]
                    for v in (pid, int(round(x)), int(round(y)), E.zz(int(round(vx))), E.zz(int(round(vy)))):
                        w.ue(v)
                    rx[pid] = [x, y, vx, vy]
                w.ue(len(gone))
                for pid in gone:
                    w.ue(pid)
                    del rx[pid]
                total += 4 + len(w.data())
                packets += 1
                since = 0.0
            errs += [np.hypot(x - rx[pid][0], y - rx[pid][1]) for pid, (x, y, _, _) in now.items()]
        print(f"  {'send only when off by > ' + str(tol) + ' px':<38}{total * 8 / 8 / 1000:>8.2f}"
              f"{packets / 8:>11.1f}{np.mean(errs):>9.1f}px{max(errs):>6.1f}px")
    print("\n  (a heartbeat packet goes out at least once a second, so the receiver always knows the data is fresh)")

# ---------------------------------------------------------------------------
# PART 3: the library, made smaller (Morse code) and timed fairly (C vs JPEG's C)
# ---------------------------------------------------------------------------
def morse_bytes(nodes):
    """Same nodes through BH's adaptive Morse code: strength learned from the last block,
    brightness sent as a change from the last block, piece and turn learned as they repeat."""
    from bhg_v3_photo import Coder, Model
    c = Coder()
    m_g = [Model(31), Model(31)]
    m_mean, m_turn, m_piece = Model(64), Model(8), Model(LIB)
    last_g, last_m, i = 0, 512, 0
    while i < len(nodes):
        s = nodes[i]; i += 1
        g, m = (s >> 10) & 31, s & 1023
        c.symbol(m_g[int(last_g > 0)], g); last_g = g
        c.integer(m_mean, m - last_m); last_m = m
        if g:
            b = nodes[i] & 0x7FFF; i += 1
            c.symbol(m_turn, b // LIB)
            c.symbol(m_piece, b % LIB)
    return len(c.finish())

def part3():
    import os
    import subprocess
    ims = V.images()
    tests = {n: np.clip(np.rint(gray(ims[n])), 0, 255).astype(np.uint8) for n in ("astronaut", "coffee", "cat", "hubble")}
    lib, _ = learn_library(8)
    lib_all = turns(lib, 8)
    print("=== PART 3: the 8x8 library with Morse code, and rebuild speed in C ===\n")
    print(f"  {'picture':<10}{'nodes only':>12}{'+ Morse code':>14}{'quality':>9}{'vs JPEG (nodes / Morse)':>26}")
    for name, im in tests.items():
        f = im.astype(np.float64)
        nodes, shape = encode(f, 8, lib_all, 6)
        db = psnr(f[:shape[0], :shape[1]], decode(nodes, shape, 8, lib_all))
        nb, mb = 2 * len(nodes), morse_bytes(nodes)
        jb = jpeg_at(db, jpeg_curve(im))
        print(f"  {name:<10}{nb:>12,}{mb:>14,}{db:>8.1f}dB{f'{nb / jb:.2f}x / {mb / jb:.2f}x':>26}")
    # rebuild speed: library in C vs JPEG decode (libjpeg via PIL, also C)
    im = tests["astronaut"]
    nodes, shape = encode(im.astype(np.float64), 8, lib_all, 6)
    d = "c"
    with open(f"{d}/nodes.bin", "wb") as fh:
        fh.write(b"".join(int(n).to_bytes(2, "big") for n in nodes))
    np.clip(np.rint(lib_all * 127), -127, 127).astype(np.int8).tofile(f"{d}/lib.bin")
    np.r_[GAINS, 0].astype(np.float32).tofile(f"{d}/gains.bin")
    ms = float(subprocess.check_output([f"{d}/lib_decode", f"{d}/nodes.bin", f"{d}/lib.bin", f"{d}/gains.bin",
                                        str(shape[1]), str(shape[0]), f"{d}/out.raw"]).decode())
    out = np.fromfile(f"{d}/out.raw", np.uint8).reshape(shape).astype(np.float64)
    db = psnr(im[:shape[0], :shape[1]].astype(np.float64), out)
    jp = jpeg_curve(im)
    jbytes = min(jp, key=lambda t: abs(t[1] - db))[2]
    reps = 200
    t0 = time.perf_counter()
    for _ in range(reps):
        np.asarray(Image.open(io.BytesIO(jbytes)).convert("L"))
    tj = (time.perf_counter() - t0) / reps * 1000
    print(f"\n  rebuild 512x512 (same quality, {db:.1f} dB):  library in C {ms:.3f} ms   vs   JPEG (libjpeg) {tj:.3f} ms"
          f"   -> library {tj / ms:.1f}x faster")
    print("  (the C library rebuild is a plain loop with no SIMD tricks; libjpeg-turbo uses SIMD)")

# ---------------------------------------------------------------------------
# PART 4: "smaller is easier to lose" - one flipped bit, fixed nodes vs Morse code
# ---------------------------------------------------------------------------
def morse_run(c, nodes=None, n_blocks=None):
    """Encode (nodes given) or decode (n_blocks given) the library nodes with Morse code."""
    from bhg_v3_photo import Model
    m_g = [Model(31), Model(31)]
    m_mean, m_turn, m_piece = Model(64), Model(8), Model(LIB)
    last_g, last_m, i, out = 0, 512, 0, []
    for _ in range(n_blocks if nodes is None else 10 ** 9):
        if nodes is not None and i >= len(nodes):
            break
        g = m = b = None
        if nodes is not None:
            s = nodes[i]; i += 1
            g, m = (s >> 10) & 31, s & 1023
        g = c.symbol(m_g[int(last_g > 0)], g)
        d = c.integer(m_mean, None if m is None else m - last_m)
        m = last_m + d
        last_g, last_m = g, m
        out.append(((g & 31) << 10) | (m & 1023))
        if g:
            if nodes is not None:
                b = nodes[i] & 0x7FFF; i += 1
            t = c.symbol(m_turn, None if b is None else b // LIB)
            p = c.symbol(m_piece, None if b is None else b % LIB)
            out.append(0x8000 | ((t * LIB + p) & 0x7FFF))
    return out

def blocks_of(nodes, n_blocks):
    """Read nodes the plain way: each STACK node starts a block; a BUBBLE right after it is its piece."""
    out, i = [], 0
    while i < len(nodes) and len(out) < n_blocks:
        s = nodes[i]; i += 1
        if s >> 15:
            continue                                   # a stray BUBBLE: skip it
        piece = nodes[i] if (s >> 10) & 31 and i < len(nodes) and nodes[i] >> 15 else None
        if piece is not None:
            i += 1
        out.append((s, piece))
    return out + [None] * (n_blocks - len(out))

def part4():
    from bhg_v3_photo import Coder
    ims = V.images()
    im = np.clip(np.rint(gray(ims["astronaut"])), 0, 255).astype(np.uint8)
    lib, _ = learn_library(8)
    lib_all = turns(lib, 8)
    nodes, shape = encode(im.astype(np.float64), 8, lib_all, 6)
    nb = (shape[0] // 8) * (shape[1] // 8)
    good_plain = blocks_of(nodes, nb)
    c = Coder()
    morse_run(c, nodes=nodes)
    mbytes = c.finish()
    good_m = blocks_of(morse_run(Coder(np.unpackbits(np.frombuffer(mbytes, np.uint8))), n_blocks=nb), nb)
    assert good_m == good_plain, "Morse round trip failed"
    rng = np.random.default_rng(5)
    print("=== PART 4: one flipped bit, nothing checking the packet (astronaut, 4,096 blocks, 300 tries) ===\n")
    for label in ("fixed 2-byte nodes", "Morse code (smaller)"):
        bad = []
        for _ in range(300):
            if label.startswith("fixed"):
                q = list(nodes)
                k = rng.integers(len(q))
                q[k] ^= 1 << int(rng.integers(16))
                got = blocks_of(q, nb)
            else:
                bits = np.unpackbits(np.frombuffer(mbytes, np.uint8)).copy()
                bits[rng.integers(len(bits))] ^= 1
                try:
                    got = blocks_of(morse_run(Coder(bits), n_blocks=nb), nb)
                except Exception:
                    got = [None] * nb
            bad.append(sum(g != o for g, o in zip(got, good_plain)) / nb * 100)
        blk = np.array(bad) * nb / 100
        print(f"  {label:<22} typical flip: {np.median(blk):5.0f} blocks wrong ({np.median(bad):4.1f}%)   "
              f"average {np.mean(bad):4.1f}%   worst {max(bad):4.1f}%   flips that hit 1 block or less: "
              f"{np.mean(blk <= 1) * 100:3.0f}%")
    print("\n  (fixed nodes: damage usually stays in one block; Morse code: everything after the flip is lost.\n"
          "   Either way the CRC catches it, and BH resends or freezes. Smaller costs more to lose.)")

if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["2", "1", "3", "4"]
    for p in parts:
        {"1": part1, "2": part2, "3": part3, "4": part4}[p]()
        print()
