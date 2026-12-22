#!/usr/bin/env python3
"""bhv_compare.py - .bhv video vs H.264 and AV1 on Shio's phone clips (Oct 21, 2026).

Clips: still_carpet.mp4 and moving_carpet.mp4 (Samsung 1080p30), first 120 frames (4 s), scaled to 640x360,
colour (Y, U, V 4:2:0: the phone's own format). Promise X = every Y, U and V sample within X of the original.

Methods
  H.264 normal        x264 'slow', CRF 23 (what a phone/app would do). No promise: worst sample is whatever it is.
  H.264 same promise  x264 'slow', constant QP lowered until no sample is more than X off
  AV1 same promise    SVT-AV1 preset 8, CRF lowered until no sample is more than X off
  BH native           .bhv base 0: wavelet keyframe every 30 frames + motion copy + fix-ups (dark matter skips)
  BH + H.264 base     .bhv base 1: x264 at the best CRF for that X + BH fix-ups (only where H.264 breaks the promise)
  BH + AV1 base       .bhv base 2: SVT-AV1 at the best CRF + BH fix-ups
  ... + teacher       same as the best wrapped one, with the learned clean-up filter (if --teacher is given)
Every .bhv is decoded again and checked: same frames as the encoder, and worst sample <= X.
Run: python bhv_compare.py <video_clips folder> [--teacher models/video_teacher.bhm] [--frames 120] [--quick]
"""
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhv  # noqa: E402

W, H = 640, 360


def stats(orig, recs):
    se = [0.0, 0.0, 0.0]; n = [0, 0, 0]; worst = 0
    for f, r in zip(orig, recs):
        for k in range(3):
            d = f[k].astype(np.int32) - r[k]
            se[k] += float((d.astype(np.float64) ** 2).sum()); n[k] += d.size; worst = max(worst, int(np.abs(d).max()))
    p = [10 * np.log10(255 ** 2 / max(se[k] / n[k], 1e-9)) for k in range(3)]
    yuv = 10 * np.log10(255 ** 2 / max(sum(se) / sum(n), 1e-9))
    return p[0], yuv, worst


def std_run(frames, fps, kind, param, mode):
    """kind 1 x264 (mode 'crf' or 'qp'), kind 2 SVT-AV1 (crf). Returns (bytes, decoded)."""
    tmp = tempfile.mkdtemp(); out = os.path.join(tmp, "v" + (".264" if kind == 1 else ".ivf"))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "30", "-i", "-"]
    if kind == 1:
        cmd += ["-c:v", "libx264", "-preset", "slow", f"-{mode}", str(param), "-pix_fmt", "yuv420p", out]
    else:
        cmd += ["-c:v", "libsvtav1", "-preset", "8", "-crf", str(param), "-pix_fmt", "yuv420p", out]
    r = subprocess.run(cmd, input=bhv.join_yuv(frames), capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace")[-2000:])
    data = open(out, "rb").read()
    return len(data), bhv.std_decode(data, W, H, kind)


def same_promise(frames, fps, kind, X):
    lo, hi = (0, 51) if kind == 1 else (1, 63)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        n, dec = std_run(frames, fps, kind, mid, "qp" if kind == 1 else "crf")
        if stats(frames, dec)[2] <= X:
            best = (mid, n, dec); lo = mid + 1
        else:
            hi = mid - 1
    return best          # None = cannot keep the promise even at its best setting


def bh_run(frames, fps, X, kind, crf, teacher=None):
    blob, recs, st = bhv.encode(frames, fps, X, kind, crf, 30, teacher)
    out, known, info = bhv.decode(blob)
    assert all((a == b).all() for f1, f2 in zip(out, recs) for a, b in zip(f1, f2)), "decoder mismatch"
    return len(blob), out, st


def main(argv):
    folder = argv[0] if argv and not argv[0].startswith("--") else os.path.join(HERE, "..", "video_clips")
    nfr = int(argv[argv.index("--frames") + 1]) if "--frames" in argv else 120
    quick = "--quick" in argv
    teacher = None
    if "--teacher" in argv:
        import bh_teacher_np as T
        p = argv[argv.index("--teacher") + 1]; teacher = T.load_bhm(p); teacher.name = os.path.basename(p)
    Xs = (4, 12) if quick else (4, 8, 12, 20)
    lines = [__doc__.strip().split("Run:")[0].strip(), ""]
    for clip in ("still_carpet", "moving_carpet"):
        frames, fps = bhv.read_video(os.path.join(folder, clip + ".mp4"), (W, H), nfr)
        secs = len(frames) / 30.0
        kb = lambda n: 8 * n / secs / 1000
        lines.append(f"\n=== {clip}: {len(frames)} frames ({secs:.0f} s), {W}x{H}, colour ===")
        n, dec = std_run(frames, fps, 1, 23, "crf")
        py, pyuv, worst = stats(frames, dec)
        lines.append(f"  H.264 normal (CRF 23): {kb(n):7,.0f} kbit/s  PSNR-Y {py:.2f}  worst sample {worst}  (no promise)")
        n, dec = std_run(frames, fps, 2, 35, "crf")
        py, pyuv, worst = stats(frames, dec)
        lines.append(f"  AV1 normal (CRF 35):   {kb(n):7,.0f} kbit/s  PSNR-Y {py:.2f}  worst sample {worst}  (no promise)")
        print("\n".join(lines[-3:]), flush=True)
        for X in Xs:
            lines.append(f"\n  Promise X={X}:   {'method':42s} {'kbit/s':>8s} {'PSNR-Y':>7s} {'PSNR-YUV':>8s} {'worst':>6s}")
            rows = []
            cant = []
            for kind in ((1,) if quick else (1, 2)):
                r = same_promise(frames, fps, kind, X)
                nm = "H.264" if kind == 1 else "AV1"
                if r is None:
                    cant.append(nm)
                else:
                    rows.append((f"{nm} same promise ({'QP' if kind == 1 else 'CRF'} {r[0]})", r[1], r[2]))
            n, dec, st = bh_run(frames, fps, X, 0, 23); rows.append(("BH native", n, dec))
            best_w = None; best_h264 = None
            for kind, crfs in ((1, (12, 16, 20, 24, 28)), (2, (18, 25, 32, 40))):
                if quick and kind == 2:
                    continue
                cand = []
                for c in crfs:
                    n, dec, st = bh_run(frames, fps, X, kind, c)
                    cand.append((n, c, dec))
                n, c, dec = min(cand, key=lambda r: r[0])
                rows.append((f"BH + {'H.264' if kind == 1 else 'AV1'} base (CRF {c})", n, dec))
                if kind == 1:
                    best_h264 = c
                if best_w is None or n < best_w[1]:
                    best_w = (kind, n, c)
            if teacher is not None:
                c = best_h264
                n, dec, st = bh_run(frames, fps, X, 1, c, teacher)
                rows.append((f"BH + H.264 + teacher (CRF {c}){'' if st.get('teacher_used') else ' [not used: did not pay]'}", n, dec))
            if cant:
                lines.append(f"  {'':15s}{' and '.join(cant)} cannot keep this promise even at the best quality setting")
            ref = rows[0][1]
            for name, n, dec in rows:
                py, pyuv, worst = stats(frames, dec)
                lines.append(f"  {'':15s}{name:44s} {kb(n):8,.0f} {py:7.2f} {pyuv:8.2f} {worst:6d}   ({n / ref:.2f}x {rows[0][0].split(' (')[0]})")
            print("\n".join(lines[-(len(rows) + 1):]), flush=True)
    text = "\n".join(lines)
    open(os.path.join(HERE, "bhv_compare_results.txt"), "w").write(text + "\n")
    print("\nsaved bhv_compare_results.txt")


if __name__ == "__main__":
    main(sys.argv[1:])
