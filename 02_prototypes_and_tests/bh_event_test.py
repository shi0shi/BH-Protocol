#!/usr/bin/env python3
"""
bh_event_test.py - an "event camera" in BH.

An event camera doesn't take pictures. Each pixel watches its own brightness and
speaks up only when it changes by a set step (C): "pixel (x, y) got brighter/darker
at time t". Still things send nothing.

We have no real event camera here, so events are made from real video the standard
way (like the v2e tool): log brightness per pixel, an event each time it crosses
the next step, timestamps spread between frames, plus sensor noise (random events).
Note: the source video is 10 frames/s, so the timing inside a frame is estimated,
not measured. A real sensor would capture motion in much finer detail.

Part 1  how many events (fixed camera vs moving camera)
Part 2  packing the events: plain list, EVT 2.0, EVT 3.0 (industry), BH nodes, BH + Morse code
Part 3  measurements instead of pictures: track people and send position + speed
Part 4  BHI picture + events = video (BHV)? compared with H.264 at the same bytes
Run: python3 bh_event_test.py
"""
import lzma
import os
import struct
import subprocess
import tempfile

import cv2
import numpy as np
from scipy import ndimage

import bhg_v7_photo as V
from bhg_overlay_v2 import SlotW, SlotR
from bhg_v3_photo import Coder, Model, to_rgb
from bhv_test import load_clip, DATA

T_RES = 100            # timestamps kept in 100-microsecond steps (10,000 per second)
NOISE_HZ = 0.1         # random noise events per pixel per second (typical sensor figure)
OFF = 10.0             # log(brightness + OFF): keeps dark pixels from firing on tiny changes

def gray(frames):
    f = frames.astype(np.float64)
    return f[..., 0] / 4 + f[..., 1] / 2 + f[..., 2] / 4

# ---------------------------------------------------------------------------
# Making events from video
# ---------------------------------------------------------------------------
def make_events(Y, fps, C, seed=0, noise=NOISE_HZ, tres=T_RES):
    """Y: (N, H, W) brightness. Returns events as array of (t_us, x, y, p) with p = +1/-1."""
    rng = np.random.default_rng(seed)
    N, H, W = Y.shape
    L = np.log(Y + OFF)
    ref = L[0].copy()
    dt = 1e6 / fps
    out = []
    for k in range(N - 1):
        a, b = L[k], L[k + 1]
        d = b - ref
        n = np.floor(np.abs(d) / C).astype(np.int64)
        idx = np.flatnonzero(n)
        if len(idx):
            cnt = n.ravel()[idx]
            pix = np.repeat(idx, cnt)
            step = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt) + 1
            s = np.sign(d.ravel()[pix])
            level = ref.ravel()[pix] + s * step * C
            av, bv = a.ravel()[pix], b.ravel()[pix]
            frac = np.clip((level - av) / np.where(bv != av, bv - av, 1), 0, 1)
            t = k * dt + frac * dt
            out.append(np.stack([t, pix % W, pix // W, s], 1))
            ref.ravel()[idx] += np.sign(d.ravel()[idx]) * cnt * C
        if noise:
            m = rng.poisson(noise * dt / 1e6, H * W)
            nidx = np.repeat(np.arange(H * W), m)
            if len(nidx):
                out.append(np.stack([k * dt + rng.random(len(nidx)) * dt, nidx % W, nidx // W,
                                     rng.choice([-1.0, 1.0], len(nidx))], 1))
    ev = np.concatenate(out)
    ev[:, 0] = np.floor(ev[:, 0] / tres) * tres
    ev = ev[np.lexsort((ev[:, 1], ev[:, 2], ev[:, 0]))]
    return ev.astype(np.int64)

# ---------------------------------------------------------------------------
# Packing formats
# ---------------------------------------------------------------------------
def plain_bytes(ev):
    return len(ev) * 8                       # 4 B time + 2 B x + 2 B y (polarity in a spare bit)

def evt2_bytes(ev):
    """Prophesee EVT 2.0: one 32-bit word per event + a TIME_HIGH word when t >> 6 changes."""
    th = ev[:, 0] >> 6
    return 4 * (len(ev) + 1 + int((np.diff(th) != 0).sum()))

def evt3_bytes(ev):
    """Prophesee EVT 3.0 (16-bit words): TIME_HIGH / TIME_LOW when they change, ADDR_Y per row,
    then ADDR_X for single events or VECT_BASE_X + 12-pixel masks for clusters."""
    words, last_hi, last_lo = 0, None, None
    t, x, y, p = ev[:, 0], ev[:, 1], ev[:, 2], ev[:, 3]
    starts = np.flatnonzero(np.r_[True, (np.diff(t) != 0) | (np.diff(y) != 0), True])
    for a, b in zip(starts[:-1], starts[1:]):
        hi, lo = t[a] >> 12, t[a] & 4095
        if hi != last_hi:
            words += 1; last_hi = hi
        if lo != last_lo:
            words += 1; last_lo = lo
        words += 1                                       # ADDR_Y
        for pol in (-1, 1):
            xs = np.sort(x[a:b][p[a:b] == pol])
            i = 0
            while i < len(xs):
                j = np.searchsorted(xs, xs[i] + 12)
                if j - i >= 3:                           # cluster: base + masks
                    words += 1
                    base = xs[i]
                    while i < len(xs) and xs[i] < base + 12:
                        k = np.searchsorted(xs, base + 12)
                        words += 1
                        i = k
                        base += 12
                        if i < len(xs) and xs[i] >= base + 12:
                            break
                else:
                    words += 1; i += 1
    return 2 * words

zz = lambda v: 2 * v if v >= 0 else -2 * v - 1
unzz = lambda z: z // 2 if z % 2 == 0 else -(z + 1) // 2

def bh_symbols(ev, tres=T_RES):
    """Events -> BH values. Per time step: dt, rows-1. Per row: dy, count-1, first x (change from the
    last row's first x), polarity. Then for each further event: x gap (0 = same pixel again), polarity."""
    syms = []
    t, x, y, p = ev[:, 0] // tres, ev[:, 1], ev[:, 2], (ev[:, 3] > 0).astype(int)
    tb = np.flatnonzero(np.r_[True, np.diff(t) != 0, True])
    last_t, last_x0 = 0, 0
    for a, b in zip(tb[:-1], tb[1:]):
        rows = np.flatnonzero(np.r_[True, np.diff(y[a:b]) != 0, True]) + a
        syms.append(("dt", int(t[a] - last_t))); last_t = t[a]
        syms.append(("nrow", len(rows) - 2))
        last_y = 0
        for r0, r1 in zip(rows[:-1], rows[1:]):
            syms.append(("dy", int(y[r0] - last_y))); last_y = y[r0]
            syms.append(("cnt", int(r1 - r0 - 1)))
            syms.append(("x0", zz(int(x[r0] - last_x0)))); last_x0 = x[r0]
            syms.append(("pol", int(p[r0])))
            for i in range(r0 + 1, r1):
                syms.append(("gap", int(x[i] - x[i - 1])))
                syms.append(("pol", int(p[i])))
    return syms

def bh_decode(values, tres=T_RES):
    """Values back to events (for the round-trip check)."""
    out, i, t, x0 = [], 0, 0, 0
    while i < len(values):
        t += values[i]; nrow = values[i + 1] + 1; i += 2
        yy = 0
        for _ in range(nrow):
            yy += values[i]; cnt = values[i + 1] + 1
            x0 += unzz(values[i + 2]); pol = values[i + 3]; i += 4
            xx = x0
            out.append((t * tres, xx, yy, 1 if pol else -1))
            for _ in range(cnt - 1):
                xx += values[i]; pol = values[i + 1]; i += 2
                out.append((t * tres, xx, yy, 1 if pol else -1))
    return np.array(out, np.int64)

def bh_nodes_bytes(syms):
    w = SlotW()
    for _, v in syms:
        w.ue(v)            # same 5-bit slot packing as BHO aligned mode
    return len(w.data()), w

def bh_morse_bytes(syms):
    """Same values through BH's adaptive "Morse code": each value's size class is learned per kind
    (and per previous size), the low bits are sent plain; polarity is learned from the last one."""
    c = Coder()
    size = {}
    pol = [Model(2), Model(2)]
    last_pol, last_n = 0, {}
    for k, v in syms:
        if k == "pol":
            c.symbol(pol[last_pol], v); last_pol = v
            continue
        n = v.bit_length()
        ctx = (k, min(last_n.get(k, 0), 6))
        if ctx not in size:
            size[ctx] = Model(24)
        c.symbol(size[ctx], n)
        last_n[k] = n
        if n > 1:
            c.uniform(1 << (n - 1), v - (1 << (n - 1)))
    return len(c.finish())

# ---------------------------------------------------------------------------
# x264 (grayscale) for comparison
# ---------------------------------------------------------------------------
def x264_gray_curve(Yu8, fps, crfs=range(10, 52, 3)):
    """H.264 on the brightness plane only. Frames go in as raw YUV with neutral color, and only the
    Y plane is read back, so no range conversion touches the numbers."""
    n, H, W = Yu8.shape
    uv = np.full((n, H // 2 * W // 2 * 2), 128, np.uint8)
    raw = np.concatenate([Yu8.reshape(n, -1), uv], 1).tobytes()
    pts = []
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "o.264")
        for crf in crfs:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}",
                            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-tune", "psnr",
                            "-crf", str(crf), "-g", "9999", "-pix_fmt", "yuv420p", "-f", "h264", out],
                           input=raw, check=True)
            dec = subprocess.check_output(["ffmpeg", "-v", "error", "-i", out, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
            dec = np.frombuffer(dec, np.uint8).reshape(n, -1)[:, :H * W].reshape(n, H, W).astype(np.float64)
            mse = np.mean((dec - Yu8) ** 2)
            pts.append((os.path.getsize(out), 10 * np.log10(255 ** 2 / mse)))
    return pts

def psnr_at_bytes(nbytes, curve):
    pts = sorted(curve)
    bs, ps = np.log([b for b, _ in pts]), [p for _, p in pts]
    if np.log(nbytes) < bs[0]:
        return None
    return float(np.interp(np.log(nbytes), bs, ps))

# ---------------------------------------------------------------------------
# Part 3: measurements instead of pictures
# ---------------------------------------------------------------------------
def track(ev, H, W, win_us=100_000, cell=4, thr=1.2, min_area=6, max_jump=30):
    """Find moving blobs in each 100 ms of events and follow them. Returns per-window object lists
    [(id, x, y, vx, vy)] in pixels and pixels per second, plus each track's path."""
    nwin = int(ev[-1, 0] // win_us) + 1
    prev, next_id, out, paths = [], 0, [], {}
    for k in range(nwin):
        e = ev[(ev[:, 0] >= k * win_us) & (ev[:, 0] < (k + 1) * win_us)]
        m = np.zeros((H // cell, W // cell))
        np.add.at(m, (e[:, 2] // cell, e[:, 1] // cell), 1)
        m = ndimage.gaussian_filter(m, 1.0)
        lab, n = ndimage.label(m > thr)
        objs = []
        for i in range(1, n + 1):
            if (lab == i).sum() < min_area:
                continue
            cy, cx = ndimage.center_of_mass(m, lab, i)
            objs.append(((cx + 0.5) * cell, (cy + 0.5) * cell))
        cur, used = [], set()
        for x, y in objs:
            best = None
            for j, (pid, px, py, *_r) in enumerate(prev):
                d = np.hypot(x - px, y - py)
                if j not in used and d < max_jump and (best is None or d < best[0]):
                    best = (d, j)
            if best:
                used.add(best[1])
                pid, px, py, pvx, pvy = prev[best[1]]
                vx = 0.5 * pvx + 0.5 * (x - px) * 1e6 / win_us
                vy = 0.5 * pvy + 0.5 * (y - py) * 1e6 / win_us
            else:
                pid, vx, vy = next_id, 0.0, 0.0
                next_id += 1
            cur.append((pid, x, y, vx, vy))
            paths.setdefault(pid, []).append((k, x, y))
        out.append(cur)
        prev = cur
    return out, paths

def measurement_bytes(windows):
    """Send each window's objects as BH numbers: count, then id, x, y, vx, vy per object.
    4-byte packet header (sequence + length + CRC-16) per window, like BHO."""
    total = 0
    for objs in windows:
        w = SlotW()
        w.ue(len(objs))
        for pid, x, y, vx, vy in objs:
            for v in (pid, int(round(x)), int(round(y)), zz(int(round(vx))), zz(int(round(vy)))):
                w.ue(v)
        total += 4 + len(w.data())
    return total

def draw_views(frame_rgb, ev, k, bg_gray, paths, H, W, path="bh_event_view.png"):
    """Left: the camera frame. Middle: 100 ms of events (red = brighter, blue = darker).
    Right: tracks of people found from events alone."""
    win = ev[(ev[:, 0] >= k * 100_000) & (ev[:, 0] < (k + 1) * 100_000)]
    evimg = np.full((H, W, 3), 255, np.uint8)
    for t_, x, y, p in win:
        evimg[y, x] = (220, 40, 40) if p > 0 else (40, 80, 220)
    trk = np.repeat(np.clip(bg_gray * 0.6 + 100, 0, 255).astype(np.uint8)[..., None], 3, 2)
    rng = np.random.default_rng(3)
    for pid, pts in paths.items():
        if len(pts) < 8:
            continue
        col = tuple(int(c) for c in rng.integers(30, 220, 3))
        xy = np.array([(x, y) for _, x, y in pts], np.int32)
        cv2.polylines(trk, [xy], False, col, 2)
        cv2.circle(trk, tuple(xy[-1]), 4, col, -1)
    gap = np.full((H, 8, 3), 255, np.uint8)
    img = np.hstack([frame_rgb, gap, evimg, gap, trk])
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

# ---------------------------------------------------------------------------
# Part 4: BHI picture + events = video?
# ---------------------------------------------------------------------------
def rebuild(Yv, ev, C, key_T, fps=10):
    """Start from a BHI-coded first frame; every event nudges its pixel one step brighter/darker."""
    N, H, W = Yv.shape
    key = np.repeat(np.clip(np.rint(Yv[0]), 0, 255).astype(np.uint8)[..., None], 3, 2)
    s, d = V.encode(key, key_T, dict(V.CFG, WEDGE=False))
    k0 = gray(np.clip(np.rint(to_rgb(d)), 0, 255)[None])[0]
    L = np.log(k0 + OFF)
    dt = 1e6 / fps
    frames = [k0]
    for k in range(1, N):
        e = ev[(ev[:, 0] >= (k - 1) * dt) & (ev[:, 0] < k * dt)]
        np.add.at(L, (e[:, 2], e[:, 1]), e[:, 3] * C)
        frames.append(np.clip(np.exp(L) - OFF, 0, 255))
    rec = np.rint(np.array(frames))
    mse = np.mean((rec - np.clip(np.rint(Yv), 0, 255)) ** 2)
    return len(s), 10 * np.log10(255 ** 2 / mse)

# ---------------------------------------------------------------------------
def main():
    from bhg_v5_photo import size_at
    vt = load_clip(f"{DATA}/vtest.avi", "scale=384:288", 0, 80)
    mm = load_clip(f"{DATA}/Megamind.avi", "scale=360:264,crop=352:256", 40, 96)
    Yv, Ym = gray(vt), gray(mm)
    N, H, W = Yv.shape
    secs = N / 10

    print("=== Part 1: how many events (step C = 0.2, about a 22% brightness change) ===\n")
    ev = make_events(Yv, 10, 0.2, tres=1000)
    em = make_events(Ym, 24, 0.2, tres=1000)
    for name, e, sc, (h, w) in (("fixed camera (vtest)", ev, secs, (H, W)),
                                ("moving camera + cuts (Megamind)", em, 96 / 24, Ym.shape[1:])):
        print(f"  {name:<34}{len(e) / sc:>10,.0f} events/s   ({len(e) / sc / (h * w):.2f} per pixel per second)")
    print(f"  (sensor noise alone: {NOISE_HZ * H * W:,.0f} events/s on the fixed camera)")

    print("\n=== Part 2: packing the fixed-camera events (8 s) ===")
    for tres in (100, 1000):
        e = make_events(Yv, 10, 0.2, tres=tres)
        syms = bh_symbols(e, tres)
        nb, w = bh_nodes_bytes(syms)
        r = SlotR(w.data())
        assert np.array_equal(bh_decode([r.ue() for _ in range(len(syms))], tres), e), "BH round trip failed"
        rows = [("plain list (8 B per event)", plain_bytes(e)),
                ("plain list + xz (general compressor)", len(lzma.compress(e.astype(np.int32).tobytes(), preset=9))),
                ("Prophesee EVT 2.0 (32-bit words)", evt2_bytes(e)),
                ("Prophesee EVT 3.0 (16-bit words)", evt3_bytes(e)),
                ("BH nodes (16-bit, 5-bit slots)", nb),
                ("BH + Morse code (adaptive)", bh_morse_bytes(syms))]
        base = rows[3][1]
        print(f"\n  time steps of {tres} microseconds, {len(e):,} events")
        print(f"  {'format':<40}{'kbit/s':>9}{'bits/event':>12}{'vs EVT 3.0':>12}")
        for label, b in rows:
            print(f"  {label:<40}{b * 8 / secs / 1000:>9,.0f}{b * 8 / len(e):>12.1f}{b / base:>11.2f}x")
    print("\n  (BH nodes round trip checked: every event decoded back exactly)")

    print("\n=== Part 3: send measurements instead (people found from events: where + speed) ===\n")
    windows, paths = track(ev, H, W)
    mb = measurement_bytes(windows)
    long_tracks = [p for p in paths.values() if len(p) >= 8]
    speeds = [np.hypot(vx, vy) for objs in windows for _, _, _, vx, vy in objs]
    print(f"  objects per 100 ms: {np.mean([len(o) for o in windows]):.1f} on average; "
          f"{len(long_tracks)} tracks lasting 0.8 s or more")
    print(f"  typical speed of moving objects: {np.median([s for s in speeds if s > 5]):.0f} px/s")
    print(f"  BH measurement stream: {mb:,} B in 8 s = {mb * 8 / secs / 1000:.1f} kbit/s "
          f"(10 updates per second, header + CRC included)")
    bg = np.median(Yv, axis=0)
    draw_views(vt[40], ev, 40, bg, paths, H, W)

    print("\n=== Part 4: BHI first picture + events = video?  (grayscale, 8 s, vs H.264 grayscale) ===\n")
    Yu8 = np.clip(np.rint(Yv), 0, 255).astype(np.uint8)
    curve = x264_gray_curve(Yu8, 10)
    print(f"  {'events':<26}{'step C':>7}{'total bytes':>13}{'quality':>9}{'H.264 at same bytes':>21}"
          f"{'H.264 bytes, same quality':>27}")
    for C, noise in ((0.1, 0), (0.2, 0), (0.3, 0), (0.2, NOISE_HZ)):
        e = make_events(Yv, 10, C, noise=noise, tres=1000)
        eb = bh_morse_bytes(bh_symbols(e, 1000))
        kb, db = rebuild(Yv, e, C, key_T=4)
        tot = kb + eb
        hp = psnr_at_bytes(tot, curve)
        top = max(curve)
        hp_txt = f"over {top[1]:.0f} dB" if tot > top[0] else (f"{hp:.1f} dB" if hp else "-")
        hb = size_at(db, curve)
        label = "perfect sensor" if not noise else "with sensor noise"
        print(f"  {label:<26}{C:>7.1f}{tot:>13,}{db:>8.1f}dB{hp_txt:>21}"
              f"{(f'{hb:,.0f} B ({tot / hb:.0f}x less)' if hb else '-'):>27}", flush=True)
    print("\n  (events: BH + Morse code. First picture: BHI v5. Rebuild = add one step per event, no smart filtering)")

if __name__ == "__main__":
    main()
