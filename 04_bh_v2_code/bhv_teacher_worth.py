#!/usr/bin/env python3
"""bhv_teacher_worth.py - "how many bits is +0.5 dB worth?" (Oct 22, 2026)

A teacher makes the .bhv picture better (dB) AND/OR the file smaller. To judge both at once, video people use one
number: "same picture quality, how many fewer bits?" (BD-rate). This script measures it on YOUR clip:
  1. encode the clip several times with the H.264 base at different base qualities (CRF), promise X kept every time
  2. draw the bits-vs-quality curve (no teacher)
  3. (with --teacher) do the same with the teacher and say how many % fewer bits it needs for the same quality
Without --teacher, give --point KBITS DB (for example the numbers the trainer printed) and it says what that point
is worth against the no-teacher curve.

USE
  python bhv_teacher_worth.py clip.mp4 --x 12                                   curve only
  python bhv_teacher_worth.py clip.mp4 --x 12 --point 340 44.56                  one teacher point vs the curve
  python bhv_teacher_worth.py clip.mp4 --x 12 --teacher models\\video_teacher.bhm  full BD-rate, with and without
Options: --size 640x360  --frames 120  --crfs 19,21,23,25,27
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhv            # noqa: E402
import bh_teacher_np as TNP   # noqa: E402


def psnr_y(frames, recs):
    m = np.mean([np.mean((f[0].astype(np.float64) - r[0]) ** 2) for f, r in zip(frames, recs)])
    return 10 * np.log10(255 * 255 / max(m, 1e-9))


def curve(frames, fps, X, crfs, teacher=None):
    secs = len(frames) * fps[1] / fps[0]
    pts = []
    for c in crfs:
        blob, recs, st = bhv.encode(frames, fps, X, 1, c, 30, teacher, teacher_check=False)
        worst = max(int(np.abs(f[k].astype(int) - r[k]).max()) for f, r in zip(frames, recs) for k in range(3))
        assert worst <= X, f"promise broken ({worst} > {X})"
        pts.append((c, 8 * len(blob) / secs / 1000, psnr_y(frames, recs)))
    return pts


def rate_at(pts, db):
    """Bits needed for quality db on a curve (straight line in log(bits) between measured points; ends extended)."""
    p = sorted(pts, key=lambda t: t[2])
    q = np.array([t[2] for t in p]); r = np.log(np.array([t[1] for t in p]))
    if db <= q[0]:
        i = 0
    elif db >= q[-1]:
        i = len(q) - 2
    else:
        i = int(np.searchsorted(q, db)) - 1
    t = (db - q[i]) / (q[i + 1] - q[i])
    return float(np.exp(r[i] + t * (r[i + 1] - r[i])))


def bd_rate(a, b):
    """Average % bits b needs vs a for the same quality (negative = b smaller), over the overlapping quality range."""
    lo = max(min(t[2] for t in a), min(t[2] for t in b)); hi = min(max(t[2] for t in a), max(t[2] for t in b))
    if hi <= lo:
        return float("nan")
    qs = np.linspace(lo, hi, 50)
    return float(100 * (np.exp(np.mean([np.log(rate_at(b, q)) - np.log(rate_at(a, q)) for q in qs])) - 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip"); ap.add_argument("--x", type=int, default=12)
    ap.add_argument("--size", default="640x360"); ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--crfs", default="19,21,23,25,27")
    ap.add_argument("--teacher"); ap.add_argument("--point", nargs=2, type=float, metavar=("KBITS", "DB"))
    a = ap.parse_args()
    size = tuple(int(v) for v in a.size.lower().split("x"))
    frames, fps = bhv.read_video(a.clip, size, a.frames)
    crfs = [int(v) for v in a.crfs.split(",")]
    base = curve(frames, fps, a.x, crfs)
    print(f"{os.path.basename(a.clip)}  X={a.x}  {size[0]}x{size[1]}  {len(frames)} frames, H.264 base, no teacher:")
    for c, k, d in base:
        print(f"  base CRF {c:2d}: {k:8,.0f} kbit/s   PSNR-Y {d:.2f} dB")
    # exchange rate on the useful part of the curve: past some CRF the fix-ups cost more than the base saves, so the
    # bits go UP again; those points are left out (that base quality is never worth choosing at this X)
    p = sorted(base, key=lambda t: t[0])
    keep = [p[0]]
    for t in p[1:]:
        if t[1] < keep[-1][1]:
            keep.append(t)
        else:
            break
    if len(keep) < 2:
        keep = p[:2]
    if len(keep) < len(p):
        print(f"  (base CRF {keep[-1][0] + 1}+ is past the turning point at X={a.x}: more bits AND worse picture)")
    slope = np.polyfit([t[2] for t in keep], np.log([t[1] for t in keep]), 1)[0]
    print(f"  on this clip, +1 dB costs about {100 * (np.exp(slope) - 1):.0f}% more bits "
          f"(+0.5 dB about {100 * (np.exp(slope / 2) - 1):.0f}%)")
    base = keep
    if a.point:
        k, d = a.point; need = rate_at(base, d)
        print(f"  point {k:,.0f} kbit/s at {d:.2f} dB: without a teacher that quality needs about {need:,.0f} kbit/s "
              f"-> {100 * (1 - k / need):.1f}% fewer bits for the same picture")
    if a.teacher:
        t = TNP.load_bhm(a.teacher); t.name = os.path.basename(a.teacher)
        tp = curve(frames, fps, a.x, crfs, t)
        print("with the teacher:")
        for (c, k, d), (_, k0, d0) in zip(tp, base):
            print(f"  base CRF {c:2d}: {k:8,.0f} kbit/s ({100 * (k / k0 - 1):+.1f}%)   PSNR-Y {d:.2f} dB ({d - d0:+.2f})")
        print(f"BD-rate (same picture quality): the teacher needs {bd_rate(base, tp):+.1f}% bits "
              f"(negative = smaller)")


if __name__ == "__main__":
    import bh_logtee
    bh_logtee.start("bhv_teacher_worth")
    main()
