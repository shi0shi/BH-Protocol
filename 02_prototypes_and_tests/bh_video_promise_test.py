"""bh_video_promise_test.py - BH promise rule on Shio's real phone video (Oct 21, 2026).
Clips: Samsung 1080p30 carpet videos (still + moving), first 120 frames (4 s), scaled to 640x360, grey only.

BH VIDEO (promise mode), per 8x8 block, per frame:
  SKIP   (dark matter) : last frame's block is still within X of the truth -> 1 flag, nothing else sent
  CHANGE (core+changes): send the difference from last frame's block, keeping as few numbers as needed
  FRESH  (new core)    : send the block on its own, keeping as few numbers as needed
  CHANGE vs FRESH: whichever costs fewer bits. Every pixel of every frame is within X of the truth (checked).
Numbers are rounded to steps of X/255, cost = a simple size+value code; flags cost their real entropy.
Baselines: (1) BH with every frame FRESH (no skip, no change) and (2) H.264 (x264, what the phone uses),
tuned to the same average quality. H.264 is the real-world bar and does NOT promise a worst pixel.
Run: python bh_video_promise_test.py <folder with still_carpet.gray / moving_carpet.gray>
"""
import math, os, subprocess, sys, tempfile
import numpy as np
from scipy.fft import dctn, idctn

W, H, B = 640, 360, 8
NB = (H // B) * (W // B)
BASIS = np.array([idctn(np.eye(64)[i].reshape(B, B), norm="ortho") for i in range(64)])   # 64 x 8 x 8


def to_blocks(f):
    return f.reshape(H // B, B, W // B, B).swapaxes(1, 2).reshape(-1, B, B)


def from_blocks(b):
    return b.reshape(H // B, W // B, B, B).swapaxes(1, 2).reshape(H, W)


def vbits(q):  # bits for integer values q (size + sign + value, Elias-gamma style)
    a = np.abs(q)
    return np.where(a == 0, 1.0, 2 * np.floor(np.log2(a + 1e-9) + 1) + 2)


def promise_code(target, X):
    """target: (N,8,8) residual or block. Keep the biggest numbers until every pixel is within X.
    Returns reconstruction and bits per block."""
    n = len(target); step = X / 255.0
    C = dctn(target, axes=(1, 2), norm="ortho").reshape(n, 64)
    Q = np.round(C / step)                                   # what would be sent
    order = np.argsort(-np.abs(C), axis=1)
    rec = np.zeros_like(target); done = np.zeros(n, bool); bits = np.zeros(n); k_used = np.zeros(n, int)
    err0 = np.abs(target).reshape(n, -1).max(1)
    done |= err0 <= X / 255.0                                 # nothing needed at all
    for k in range(64):
        idx = order[:, k]
        add = (Q[np.arange(n), idx] * step)[:, None, None] * BASIS[idx]
        rec = np.where(done[:, None, None], rec, rec + add)
        k_used = np.where(done, k_used, k + 1)
        ok = np.abs(rec - target).reshape(n, -1).max(1) <= X / 255.0 + 1e-9
        done |= ok
        if done.all():
            break
    bad = ~done                                               # rounding still breaks the promise: send pixels directly
    if bad.any():
        q = np.round(target[bad] / (2 * step))               # pixel step 2X -> every pixel within X
        rec[bad] = q * 2 * step
        bits[bad] = 6 + vbits(q).reshape(bad.sum(), -1).sum(1)
    for i in range(n):
        if bad[i]:
            continue
        k = k_used[i]
        if k:
            kept = order[i, :k]
            bits[i] = 6 + math.log2(math.comb(64, k)) + vbits(Q[i, kept]).sum()
        else:
            bits[i] = 6
    return rec, bits


def ent(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def bh_video(frames, X, use_time=True):
    prev = None; total = 0.0; worst = 0.0; mse = 0.0; modes = np.zeros(3)
    for f in frames:
        tb = to_blocks(f)
        fresh_rec, fresh_bits = promise_code(tb, X)
        if prev is None or not use_time:
            rec, bits = fresh_rec, fresh_bits + 1; modes[2] += NB
        else:
            pb = to_blocks(prev)
            skip = np.abs(tb - pb).reshape(NB, -1).max(1) <= X / 255.0
            ch_rec, ch_bits = promise_code(tb - pb, X); ch_rec = pb + ch_rec
            use_ch = ch_bits < fresh_bits
            rec = np.where(skip[:, None, None], pb, np.where(use_ch[:, None, None], ch_rec, fresh_rec))
            bits = np.where(skip, 0.0, np.minimum(ch_bits, fresh_bits) + 1)
            ps = skip.mean(); bits = bits + ent(ps)               # skip flag at its real cost
            modes += [skip.sum(), (~skip & use_ch).sum(), (~skip & ~use_ch).sum()]
        out = from_blocks(rec); prev = out
        total += bits.sum(); worst = max(worst, np.abs(out - f).max()); mse += np.mean((out - f) ** 2)
    n = len(frames)
    return dict(kbps=total * 30 / n / 1000, worst=worst * 255, psnr=10 * math.log10(1 / (mse / n)),
                modes=modes / modes.sum(), last=prev)


def x264(frames, crf, tmp):
    raw = os.path.join(tmp, "in.gray"); mp4 = os.path.join(tmp, "o.mp4"); dec = os.path.join(tmp, "dec.gray")
    (np.clip(frames * 255, 0, 255).round().astype(np.uint8)).tofile(raw)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", "30",
                    "-i", raw, "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p", mp4], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "gray", dec], check=True)
    d = np.fromfile(dec, np.uint8).reshape(-1, H, W)[:len(frames)] / 255.0
    o = np.clip(frames * 255, 0, 255).round() / 255.0
    mse = np.mean((d - o) ** 2)
    return dict(kbps=os.path.getsize(mp4) * 8 * 30 / len(frames) / 1000, psnr=10 * math.log10(1 / mse),
                worst=np.abs(d - o).max() * 255)


def main(folder):
    out = []; tmp = tempfile.mkdtemp()
    for name in ("still_carpet", "moving_carpet"):
        fr = np.fromfile(os.path.join(folder, name + ".gray"), np.uint8).reshape(-1, H, W)[:120].astype(float) / 255
        out.append(f"\n{name}: 120 frames (4 s), 640x360 grey")
        out.append(f"{'method':<30} {'kbit/s':>8} {'avg PSNR':>9} {'worst pixel':>12}")
        for X in (12, 20):
            r = bh_video(fr, X); r0 = bh_video(fr, X, use_time=False)
            out.append(f"{'BH promise X=%d, every frame fresh' % X:<30} {r0['kbps']:8.0f} {r0['psnr']:8.1f}dB {r0['worst']:9.0f}/255")
            out.append(f"{'BH promise X=%d + skip/change' % X:<30} {r['kbps']:8.0f} {r['psnr']:8.1f}dB {r['worst']:9.0f}/255"
                       f"   (blocks: {100*r['modes'][0]:.0f}% skip, {100*r['modes'][1]:.0f}% change, {100*r['modes'][2]:.0f}% fresh)")
            # H.264 at the same average quality
            best = None
            for crf in range(10, 46):
                h = x264(fr, crf, tmp)
                if h["psnr"] <= r["psnr"]:
                    best = h; break
                best = h
            out.append(f"{'H.264 (x264 slow), same avg':<30} {best['kbps']:8.0f} {best['psnr']:8.1f}dB {best['worst']:9.0f}/255")
            same = None
            for crf in range(30, -1, -1):                        # H.264 made to keep the SAME promise
                h = x264(fr, crf, tmp)
                if h["worst"] <= X + 0.5:
                    same = h; break
            if same:
                out.append(f"{'H.264, same promise (worst<=X)':<30} {same['kbps']:8.0f} {same['psnr']:8.1f}dB {same['worst']:9.0f}/255")
            else:
                out.append(f"{'H.264, same promise (worst<=X)':<30} {'never, even at its best setting':>30}")
            if X == 20:
                np.save(os.path.join(folder, name + "_bh_last.npy"), r["last"])
    txt = "\n".join(out); print(txt)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bh_video_promise_results.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
