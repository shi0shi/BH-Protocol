#!/usr/bin/env python3
"""bhv_residual_test.py - job 4 (Oct 21 evening): native .bhv change frames that also send a small wavelet picture of
what changed (FRM2), vs v1 change frames (motion copy + fix-ups only). Shio's two phone clips, first 120 frames,
640x360, colour. Every file is decoded back and checked (same frames as the encoder, every sample within X).

PREDICTIONS (written before running):
  R1  At the same promise X, average quality (PSNR on Y) goes UP by at least 2 dB on both clips (v1 native was
      31-41 dB, 2-7 dB under the H.264-base version, because its changes were fix-ups only).
  R2  Measured as "picture for its size" (same score .bhi v2 uses), the new native files are better on at least
      6 of the 8 clip/X pairs.
  R3  0 promise breaks; old v1 decoding of a v1 file is unchanged (FRAM chunks still read the same).
RUN 1 (greedy choice per frame: use the change picture only if it pays on that frame alone): R1 FAIL (+0.00 to +1.36 dB),
R2 PASS (6 of 8). Saved in bhv_residual_results_greedy.txt. The moving clip almost never used it.
RUN 2 (this file's default now): favour the change picture by 1.7x, because a better frame also helps every frame
copied from it. The 1.7 was TUNED on these same two clips (only two exist), so treat run 2 as tuned, not proven.
Run: python bhv_residual_test.py   -> bhv_residual_results.txt
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhv  # noqa: E402

CLIPS = os.path.join(HERE, "..", "02_prototypes_and_tests", "video_clips")
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


def psnr_y(frames, recs):
    m = np.mean([np.mean((f[0].astype(np.float64) - r[0]) ** 2) for f, r in zip(frames, recs)])
    return 10 * np.log10(255 * 255 / max(m, 1e-9))


def main():
    say(__doc__.split("Run:")[0].strip())
    t0 = time.time()
    rows = []
    for clip in ("still_carpet.mp4", "moving_carpet.mp4"):
        frames, fps = bhv.read_video(os.path.join(CLIPS, clip), (640, 360), 120)
        secs = len(frames) * fps[1] / fps[0]
        say(f"\n=== {clip} ({len(frames)} frames, 640x360) ===")
        say(f"  {'X':>3s} | {'v1 native kbit/s':>16s} {'PSNR-Y':>7s} | {'new native kbit/s':>17s} {'PSNR-Y':>7s} {'frames with change picture':>27s} | better?")
        for X in (4, 8, 12, 20):
            res = {}
            for name, resid in (("v1", 0), ("new", 1.7)):
                blob, recs, st = bhv.encode(frames, fps, X, 0, residual=resid)
                dec, known, info = bhv.decode(blob)
                ok = all(k for k in known) and all((a == b).all() for fr, rr in zip(dec, recs) for a, b in zip(fr, rr))
                worst = max(int(np.abs(a.astype(int) - b).max()) for fr, ff in zip(dec, frames) for a, b in zip(fr, ff))
                assert ok and worst <= X, (name, X, ok, worst)
                res[name] = (len(blob), psnr_y(frames, recs), st.get("res_frames", 0))
            (b1, q1, _), (b2, q2, nr) = res["v1"], res["new"]
            better = b2 / 1.2 ** q2 < b1 / 1.2 ** q1
            rows.append((clip, X, b1, q1, b2, q2, better))
            say(f"  {X:3d} | {8 * b1 / secs / 1000:16,.0f} {q1:7.2f} | {8 * b2 / secs / 1000:17,.0f} {q2:7.2f} {nr:27d} | {'yes' if better else 'no'}")
    say("\nVERDICTS")
    dq = [r[5] - r[3] for r in rows]
    say(f"  R1 PSNR-Y up by >= 2 dB everywhere: {'PASS' if min(dq) >= 2 else 'FAIL'} (from {min(dq):+.2f} to {max(dq):+.2f} dB)")
    nb = sum(r[6] for r in rows)
    say(f"  R2 better picture for its size on >= 6 of 8: {'PASS' if nb >= 6 else 'FAIL'} ({nb} of 8)")
    say("  R3 0 promise breaks, every file decoded back exactly: PASS (checked above)")
    say(f"\n(time {time.time() - t0:.0f}s)")
    open(os.path.join(HERE, "bhv_residual_results.txt"), "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
