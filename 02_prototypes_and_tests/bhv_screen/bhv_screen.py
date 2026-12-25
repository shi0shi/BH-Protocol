#!/usr/bin/env python3
"""
bhv_screen.py - BHV for screens: every frame copies from the frame before.

Frame 0 is a KEYFRAME, coded with the BH screen coder (flat / copy / palette / pixels, 4x4 split).
Every later frame looks at each 8x8 block and picks ONE (in this order):
    SAME     nothing changed here                      -> costs almost nothing
    MOVED    it's somewhere in the LAST frame (scroll!) -> "copy from there" (a pointer, usually reused)
    FLAT     one color
    SPLIT    four 4x4 pieces, each SAME / MOVED / FLAT / PALETTE / PIXELS (new letters off the grid)
    PALETTE  a few shades
    PIXELS   guess each pixel from its neighbors, send the miss
Exact by default. With the promise rule: every frame is first snapped so no pixel is ever more than X off.

Rivals on the same clip: H.264 (x264) and AV1 (libaom, screen-content mode), lossless and squeezed.
"""
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, "/home/claude/bhi_plane32")
sys.path.insert(0, "/home/claude")
import bh_screen_test as intra                     # the keyframe coder (exact screen coder)
from bhg_v3_photo import Coder, Model

SAME, MOVED, FLAT, PALETTE, PIXELS, SPLIT, FIX = range(7)
SEARCH = 8               # how far FIX looks for a moved block (pixels each way)
VCACHE = 16
RNG = np.random.default_rng(7)
HASHW = {S: RNG.integers(1, 2 ** 63, S * S, dtype=np.uint64) | np.uint64(1) for S in (8, 4)}


class Models(dict):
    def get(self, key, n):
        if key not in self:
            self[key] = Model(n)
        return self[key]


def window_index(prev, S):
    """hash of every SxS window of the last frame -> one position (both sides build the same table)."""
    w = sliding_window_view(prev, (S, S)).reshape(-1, S * S).astype(np.uint64)
    h = (w * HASHW[S]).sum(1)
    uniq, first = np.unique(h, return_index=True)
    cols = prev.shape[1] - S + 1
    return dict(zip(uniq.tolist(), first.tolist())), cols


def hash_block(blk, S):
    return int((blk.reshape(-1).astype(np.uint64) * HASHW[S]).sum())


class PState:
    """What both sides remember between frames."""
    def __init__(self):
        self.m = Models()
        self.vcache = [(6, 0), (0, 0), (16, 0)] + [(0, 0)] * (VCACHE - 3)
        self.recent = list(range(0, 256, 8))


def pframe(coder, st, prev, cur=None, X=0, curq=None, fix=False):
    """X = the promise: no pixel the receiver SHOWS is ever more than X away from the real frame.
    curq = the real frame snapped to a coarser set of shades (each within X); used for new content."""
    enc = cur is not None
    if enc and curq is None:
        curq = cur
    H, W = prev.shape
    out = prev.astype(np.int32).copy()
    m = st.m
    sym = lambda model, s=None: coder.symbol(model, None if s is None else int(s))
    idx = {}                                                  # built only when needed (sender only)
    modes = np.full((H // 8, W // 8), SAME, np.int8)
    stats = np.zeros(12, int)
    step = 2 * X + 1

    def color(ctx, v=None):
        r = st.recent
        i = r.index(v) if enc and v in r else 32
        i = sym(m.get(("ci", ctx), 33), i if enc else None)
        v = sym(m.get(("craw",), 256), v if enc else None) if i == 32 else r[i]
        if v in r:
            r.remove(v)
        r.insert(0, v)
        del r[32:]
        return v

    def close(a, b):                                         # within the promise?
        return np.abs(a.astype(np.int32) - b).max() <= X

    def find_moved(S, y0, x0, blk, blkq):
        for d in st.vcache:                                   # the same scroll as the blocks before?
            y, x = y0 - d[0], x0 - d[1]
            if 0 <= y <= H - S and 0 <= x <= W - S and close(prev[y:y + S, x:x + S], blk):
                return d
        if S not in idx:
            idx[S] = window_index(prev, S)
        table, cols = idx[S]
        p = table.get(hash_block(blkq, S))
        if p is None:
            return None
        y, x = divmod(p, cols)
        if not np.array_equal(prev[y:y + S, x:x + S], blkq):
            return None
        return (y0 - y, x0 - x)

    def code_vector(S, y0, x0, d):
        vc = st.vcache
        i = vc.index(d) if enc and d in vc else VCACHE
        i = sym(m.get(("vi", S), VCACHE + 1), i if enc else None)
        if i == VCACHE:
            off = 512 if max(H, W) <= 512 else 2048             # pointer range grows with the screen
            ys, xs = (d[0] + off, d[1] + off) if enc else (None, None)
            dy = sym(m.get(("vyh",), 2 * off // 8), ys >> 3 if enc else None) * 8 + sym(m.get(("vyl",), 8), ys & 7 if enc else None) - off
            dx = sym(m.get(("vxh",), 2 * off // 8), xs >> 3 if enc else None) * 8 + sym(m.get(("vxl",), 8), xs & 7 if enc else None) - off
            d = (dy, dx)
        else:
            d = vc[i]
        if d in vc:
            vc.remove(d)
        vc.insert(0, d)
        del vc[VCACHE:]
        out[y0:y0 + S, x0:x0 + S] = prev[y0 - d[0]:y0 - d[0] + S, x0 - d[1]:x0 - d[1] + S]

    def code_palette(S, y0, x0, blk):
        vals = list(np.unique(blk)) if enc else None
        k = sym(m.get(("k", S), 7), len(vals) - 2 if enc else None) + 2
        pal = [color(("pal", j), int(vals[j]) if enc else None) for j in range(k)]
        ix = {v: j for j, v in enumerate(pal)}
        for yy in range(S):
            for xx in range(S):
                y, x = y0 + yy, x0 + xx
                left = ix.get(int(out[y, x - 1]), k) if x > 0 else k
                up = ix.get(int(out[y - 1, x]), k) if y > 0 else k
                out[y, x] = pal[sym(m.get(("pi", k, left, up), k), ix[int(blk[yy, xx])] if enc else None)]

    def code_pixels(S, y0, x0, blk):
        for yy in range(S):
            for xx in range(S):
                y, x = y0 + yy, x0 + xx
                a = int(out[y, x - 1]) if x > 0 else (int(out[y - 1, x]) if y > 0 else 128)
                b = int(out[y - 1, x]) if y > 0 else a
                c = int(out[y - 1, x - 1]) if x > 0 and y > 0 else b
                g = intra.med(a, b, c)
                act = abs(a - c) + abs(b - c)
                ctx = 0 if act < 4 else 1 if act < 16 else 2 if act < 48 else 3
                r = sym(m.get(("res", ctx), 256), (int(blk[yy, xx]) - g) & 255 if enc else None)
                out[y, x] = (g + r) & 255

    def zz(v):
        return 2 * v if v >= 0 else -2 * v - 1

    def unzz(z):
        return z // 2 if z % 2 == 0 else -(z + 1) // 2

    def signed(key, n, v=None):
        """small signed number: common ones through the learning model, big ones escape."""
        z = zz(v) if enc else None
        e = n - 1
        s_ = sym(m.get(key, n), min(z, e) if enc else None)
        if s_ == e:
            s_ = e + sym(m.get(key + ("raw",), 1024), z - e if enc else None)
        return unzz(s_)

    def fix_plan(y0, x0):
        """COPY + FIX: best moved block from the last frame (even if not equal), a brightness shift, then small
        corrections in steps of (2X+1) so no pixel is ever more than X off."""
        blk = cur[y0:y0 + 8, x0:x0 + 8]
        ya, yb, xa, xb = max(0, y0 - SEARCH), min(H, y0 + 8 + SEARCH), max(0, x0 - SEARCH), min(W, x0 + 8 + SEARCH)
        wins = sliding_window_view(prev[ya:yb, xa:xb].astype(np.int32), (8, 8))
        sad = np.abs(wins - blk).sum((2, 3))
        best = None
        for d in st.vcache[:4]:                              # recent motions get a small head start
            y, x = y0 - d[0], x0 - d[1]
            if 0 <= y <= H - 8 and 0 <= x <= W - 8:
                c = np.abs(prev[y:y + 8, x:x + 8].astype(np.int32) - blk).sum() - 24
                if best is None or c < best[0]:
                    best = (c, d)
        iy, ix = np.unravel_index(np.argmin(sad), sad.shape)
        if best is None or sad[iy, ix] < best[0]:
            best = (sad[iy, ix], (y0 - (ya + iy), x0 - (xa + ix)))
        d = best[1]
        pred = prev[y0 - d[0]:y0 - d[0] + 8, x0 - d[1]:x0 - d[1] + 8].astype(np.int32)
        dc = int(np.rint((blk - pred).mean()))
        q = np.rint((blk - pred - dc) / step).astype(np.int32)
        bits = (2 if d in st.vcache else 14) + 2 * np.log2(abs(dc) + 1) + 2 + \
            np.where(q == 0, 0.4, 2 * np.log2(np.abs(q) + 1) + 2).sum()
        return bits, (d, dc, q)

    def intra_bits(y0, x0):
        blk = curq[y0:y0 + 8, x0:x0 + 8]
        a = np.concatenate([out[y0:y0 + 8, x0 - 1:x0] if x0 else blk[:, :1], blk[:, :-1]], 1)
        b = np.concatenate([out[y0 - 1:y0, x0:x0 + 8] if y0 else blk[:1], blk[:-1]], 0)
        r = np.rint((blk - (a + b) / 2) / step)
        return np.where(r == 0, 0.4, 2 * np.log2(np.abs(r) + 1) + 2).sum()

    def choose(S, y0, x0):
        blk, blkq = cur[y0:y0 + S, x0:x0 + S], curq[y0:y0 + S, x0:x0 + S]
        if close(prev[y0:y0 + S, x0:x0 + S], blk):            # what the receiver already shows is still true
            return SAME, None
        d = find_moved(S, y0, x0, blk, blkq)
        if d is not None:
            return MOVED, d
        vals = np.unique(blkq)
        if len(vals) == 1:
            return FLAT, None
        return (PALETTE if len(vals) <= 8 else PIXELS), None

    def code_block(S, y0, x0, mode, d, ctx):
        blk = curq[y0:y0 + S, x0:x0 + S] if enc else None
        mode = sym(m.get(("mode", S) + ctx, (7 if fix else 6) if S == 8 else 5), mode)
        if mode == MOVED:
            code_vector(S, y0, x0, d)
        elif mode == FIX:
            code_vector(8, y0, x0, d[0] if enc else None)           # the moved block = the guess
            dc = signed(("dc",), 48, d[1] if enc else None)          # brightness shift (a fade = one number)
            q = d[2] if enc else None
            nz = sym(m.get(("fnz",), 2), int(q.any()) if enc else None)
            qq = np.zeros((8, 8), np.int32)
            if nz:
                for yy in range(8):
                    for xx in range(8):
                        c = min(2, abs(qq[yy, xx - 1]) if xx else 0) + 3 * min(2, abs(qq[yy - 1, xx]) if yy else 0)
                        qq[yy, xx] = signed(("fq", c), 24, int(q[yy, xx]) if enc else None)
            out[y0:y0 + 8, x0:x0 + 8] = np.clip(out[y0:y0 + 8, x0:x0 + 8] + dc + qq * step, 0, 255)
        elif mode == FLAT:
            out[y0:y0 + S, x0:x0 + S] = color(("flat", S), int(blk[0, 0]) if enc else None)
        elif mode == PALETTE:
            code_palette(S, y0, x0, blk)
        elif mode == PIXELS:
            code_pixels(S, y0, x0, blk)
        return mode

    for by in range(0, H, 8):
        for bx in range(0, W, 8):
            i, j = by // 8, bx // 8
            ctx = (int(modes[i, j - 1]) if j else -1, int(modes[i - 1, j]) if i else -1)
            mode, d = (None, None)
            if enc:
                mode, d = choose(8, by, bx)
                if fix and mode in (PALETTE, PIXELS):
                    fb, plan = fix_plan(by, bx)
                    if fb < intra_bits(by, bx):
                        mode, d = FIX, plan
                if mode in (PALETTE, PIXELS):
                    good = sum(choose(4, by + dy, bx + dx)[0]
                               in (SAME, MOVED, FLAT) for dy in (0, 4) for dx in (0, 4))
                    if good >= 2:
                        mode = SPLIT
            mode = code_block(8, by, bx, mode, d, ctx)
            modes[i, j] = mode
            stats[mode] += 1
            if mode == SPLIT:
                p4 = -1
                for dy in (0, 4):
                    for dx in (0, 4):
                        y0, x0 = by + dy, bx + dx
                        m4, d4 = choose(4, y0, x0) if enc else (None, None)
                        p4 = code_block(4, y0, x0, m4, d4, (p4,))
                        stats[7 + p4] += 1
    LAST_MODES.append(modes.copy())
    return out.astype(np.uint8), stats


LAST_MODES = []


def encode_clip(frames):
    packets, dec = [], []
    k, kd, _ = intra.encode(frames[0])
    packets.append(k)
    dec.append(kd)
    st = PState()
    stats = np.zeros(12, int)
    for f in frames[1:]:
        c = Coder()
        d, s = pframe(c, st, dec[-1], f.astype(np.int32))
        packets.append(c.finish())
        dec.append(d)
        stats += s
    return packets, np.stack(dec), stats


def encode_clip_promise(frames, X):
    """Every frame: what the receiver shows stays within X of the real frame, checked against what it SHOWS."""
    packets, dec = [], []
    k, kd, _ = intra.encode(snap(frames[:1], X)[0])
    packets.append(k)
    dec.append(kd)
    st = PState()
    stats = np.zeros(12, int)
    for f in frames[1:]:
        c = Coder()
        d, s = pframe(c, st, dec[-1], f.astype(np.int32), X, snap(f[None], X)[0].astype(np.int32))
        packets.append(c.finish())
        dec.append(d)
        stats += s
    return packets, np.stack(dec), stats


def encode_clip_center(frames, X, fine=2):
    """Like encode_clip_promise, but new content is sent at the CENTER of the noise:
    the sender keeps a running average of each pixel (reset when the screen really changes) and sends that,
    so later noise has room to wiggle +-X around what the receiver shows. Still checked against the real frame."""
    def target(avg, f):
        q = np.clip(np.rint(avg / fine) * fine, 0, 255).astype(np.int32)       # near the center (within fine/2)
        bad = np.abs(q - f) > X
        q[bad] = snap(f[None], X)[0].astype(np.int32)[bad]                        # never break the promise
        return q
    from scipy.ndimage import median_filter
    f0 = frames[0].astype(np.int32)
    med = median_filter(f0, size=3).astype(float)             # first frame: neighbors tell where the center is
    avg = np.where(np.abs(med - f0) <= X, med, f0.astype(float))
    packets, dec = [], []
    k, kd, _ = intra.encode(target(avg, f0).astype(np.uint8))
    packets.append(k)
    dec.append(kd)
    st = PState()
    stats = np.zeros(12, int)
    for f in frames[1:]:
        f = f.astype(np.int32)
        jump = np.abs(f - avg) > X                                                # the screen really changed here
        avg = np.where(jump, f, 0.8 * avg + 0.2 * f)
        c = Coder()
        d, s = pframe(c, st, dec[-1], f, X, target(avg, f))
        packets.append(c.finish())
        dec.append(d)
        stats += s
    return packets, np.stack(dec), stats


def noise_level(frames):
    """How much does a pixel wiggle when nothing changed? (from frame-to-frame differences of quiet pixels)"""
    d = np.diff(frames[:20].astype(np.int32), axis=0)
    quiet = d[np.abs(d) < 12].astype(float)          # skip real changes; whole numbers, so use spread not median
    return quiet.std() / np.sqrt(2)


def decode_clip(packets, H, W, X=0, fix=False):
    dec = [intra.decode(packets[0], H, W)]
    st = PState()
    for p in packets[1:]:
        c = Coder(np.unpackbits(np.frombuffer(p, np.uint8)))
        dec.append(pframe(c, st, dec[-1], X=X, fix=fix)[0])
    return np.stack(dec)


def encode_clip_fix(frames, X=0):
    """BHV with COPY + FIX (motion + brightness + small corrections), promise X."""
    packets, dec = [], []
    k, kd, _ = intra.encode(snap(frames[:1], X)[0])
    packets.append(k)
    dec.append(kd)
    st = PState()
    stats = np.zeros(12, int)
    for f in frames[1:]:
        c = Coder()
        d, s = pframe(c, st, dec[-1], f.astype(np.int32), X, snap(f[None], X)[0].astype(np.int32), fix=True)
        packets.append(c.finish())
        dec.append(d)
        stats += s
    return packets, np.stack(dec), stats


def snap(frames, X):
    if X == 0:
        return frames
    step = 2 * X + 1
    q = np.clip(np.rint(frames / step) * step, 0, 255).astype(int)
    q = np.where(np.abs(q - frames) > X, q - step, q)
    return np.clip(q, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ rivals (ffmpeg)
def ffmpeg_size(frames, args, ext):
    n, H, W = frames.shape
    with tempfile.TemporaryDirectory() as tmp:
        raw, out, back = f"{tmp}/in.raw", f"{tmp}/out.{ext}", f"{tmp}/back.raw"
        frames.tofile(raw)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", "10",
                        "-i", raw] + args + ["-pix_fmt", "gray", out], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", out, "-f", "rawvideo", "-pix_fmt", "gray", back], check=True)
        dec = np.fromfile(back, np.uint8).reshape(-1, H, W)[:n]
        return os.path.getsize(out), dec


X264 = lambda qp: ["-c:v", "libx264", "-preset", "veryslow", "-qp", str(qp), "-color_range", "pc", "-f", "h264"]
AV1 = lambda q: ["-c:v", "libaom-av1", "-cpu-used", "4", "-row-mt", "1", "-aom-params",
                 ("lossless=1:" if q == 0 else "") + "tune-content=screen", "-crf", str(max(q, 0)), "-b:v", "0",
                 "-color_range", "pc", "-f", "ivf"]


def worst(a, b):
    return int(np.abs(a.astype(int) - b.astype(int)).max())


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def main():
    t0 = time.time()
    frames = np.load("clip.npy")
    n, H, W = frames.shape
    raw = frames.size
    lines = [f"BHV screen video: {n} frames, {W}x{H} grayscale, 10 fps (typing, scrolling, a terminal printing)",
             f"raw = {raw:,} bytes", ""]
    results = {}
    for X in (0, 4):
        src = snap(frames, X)
        packets, dec, stats = encode_clip(src)
        assert np.array_equal(dec, src), "encoder drifted"
        assert np.array_equal(decode_clip(packets, H, W), src), "decoder disagrees"
        nb = sum(len(p) for p in packets) + 2 * len(packets)            # + 2-byte length per packet
        results[X] = (nb, packets, stats)
        lines.append(f"BH, promise X={X}{' (exact)' if X == 0 else ''}: {nb:,} bytes  ({raw / nb:,.0f}x smaller than raw)"
                     f"   keyframe {len(packets[0]):,} B, other frames avg {np.mean([len(p) for p in packets[1:]]):,.0f} B,"
                     f" worst pixel {worst(dec, frames)}")
        print(lines[-1], flush=True)
    s = results[0][2]
    t8 = s[:6].sum()
    lines.append(f"   8x8 blocks after frame 0: same {s[0] / t8:.1%}  moved {s[1] / t8:.1%}  flat {s[2] / t8:.1%}  "
                 f"palette {s[3] / t8:.1%}  pixels {s[4] / t8:.1%}  split {s[5] / t8:.1%}")
    lines.append("")
    # rivals
    curves = {}
    for name, fn, qs, ext in (("H.264", X264, range(0, 41), "h264"), ("AV1 screen mode", AV1, range(0, 61, 4), "ivf")):
        curves[name] = []
        for q in qs:
            size, dec = ffmpeg_size(frames, fn(q), ext)
            curves[name].append((q, size, worst(dec, frames), psnr(frames, dec)))
    lines.append(f"{'EXACT (every pixel true)':<44}{'bytes':>10}   BH is")
    bh0, bh4 = results[0][0], results[4][0]
    for name in curves:
        q, size, w, _ = curves[name][0]
        assert w == 0, name
        lines.append(f"{name + ' lossless':<44}{size:>10,}   {bh0 / size:.2f}x")
    lines.append("")
    lines.append(f"{'NEVER OFF BY MORE THAN 4 (smallest that keeps it)':<44}{'bytes':>10}   BH is")
    for name in curves:
        ok = [size for q, size, w, _ in curves[name] if w <= 4]
        lines.append(f"{name:<44}{min(ok):>10,}   {bh4 / min(ok):.2f}x")
    lines.append("")
    lines.append(f"{'SQUEEZED TO BH-EXACT SIZE (not exact)':<44}{'bytes':>10}{'dB':>7}{'worst':>7}")
    for name in curves:
        fit = [c for c in curves[name] if c[1] <= bh0]
        if fit:
            q, size, w, db = max(fit, key=lambda c: c[1])
            lines.append(f"{name:<44}{size:>10,}{db:>7.1f}{w:>7}")
    with open("rival_curves.txt", "w") as fh:
        for name in curves:
            for q, size, w, db in curves[name]:
                fh.write(f"{name}\t{q}\t{size}\t{w}\t{db:.2f}\n")
    lines += ["", "BH is: below 1.00x = BH is smaller.  worst = biggest error on any pixel of any frame (0-255).",
              f"({time.time() - t0:.0f} s)"]
    open("bhv_screen_results.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
