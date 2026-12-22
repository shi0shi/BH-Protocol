#!/usr/bin/env python3
"""bh_teacher_cpu.py - train a SMALL BH teacher on any computer (numpy only, no GPU). Same data, same model file
format and same exact integer maths as the RTX 3090 trainer (bh_teacher_train.py); just a much smaller net and
far fewer steps. Good for checking that everything works before a long GPU run.

  python bh_teacher_cpu.py --kind video --data clips_folder --test test_folder --out models/video_teacher_cpu.bhm
  python bh_teacher_cpu.py --kind image --data photos_folder --out models/image_teacher_cpu.bhm
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bh_teacher_np as TNP   # noqa: E402
from bh_teacher_data import VIDEO_EXT, IMAGE_EXT, list_files, build_video_pairs, build_image_pairs, pick_test, test_table  # noqa: E402


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255 * 255 / m)


def sample(pairs, n, P, rng):
    xs, ys = [], []
    w = np.array([o.shape[0] * o.shape[1] for o, _, _ in pairs], float); w /= w.sum()
    for i in rng.choice(len(pairs), n, p=w):
        o, b, q = pairs[i]
        y0 = rng.integers(0, o.shape[0] - P + 1); x0 = rng.integers(0, o.shape[1] - P + 1)
        oc = o[y0:y0 + P, x0:x0 + P].astype(np.float32); bc = b[y0:y0 + P, x0:x0 + P].astype(np.float32)
        xs.append(np.concatenate([(bc - 128) / 64, np.full((P, P, 1), (q - 128) / 64, np.float32)], 2))
        ys.append((oc - bc) / 64)
    return np.stack(xs), np.stack(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["video", "image"], default="video")
    ap.add_argument("--data", required=True); ap.add_argument("--test")
    ap.add_argument("--out", default=os.path.join(HERE, "models", "teacher_cpu.bhm"))
    ap.add_argument("--base", choices=["h264", "av1"], default="h264")
    ap.add_argument("--size", default="640x360"); ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--crfs", default="18,23,28,33"); ap.add_argument("--steps-img", default="6,8,11,16,22,32")
    ap.add_argument("--width", type=int, default=16); ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=64)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cache = os.path.join(HERE, "teacher_cache"); os.makedirs(cache, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    exts = VIDEO_EXT if a.kind == "video" else IMAGE_EXT + VIDEO_EXT
    files = list_files(a.data, exts); tfiles = list_files(a.test, exts) if a.test else []
    if a.kind == "video":
        size = tuple(int(v) for v in a.size.lower().split("x")); crfs = [int(v) for v in a.crfs.split(",")]
        pairs = build_video_pairs(files, size, a.frames, crfs, a.base, cache)
        test = build_video_pairs(tfiles, size, a.frames, crfs, a.base, cache) if tfiles else []
        planes = 1
    else:
        steps = [float(v) for v in a.steps_img.split(",")]
        pairs = build_image_pairs(files, steps, cache, 1000)
        test = build_image_pairs(tfiles, steps, cache, 1000) if tfiles else []
        planes = 3
    if not test:
        idx = rng.permutation(len(pairs)); k = max(1, len(pairs) // 10)
        test = [pairs[i] for i in idx[:k]]; pairs = [pairs[i] for i in idx[k:]]
    print(f"{len(pairs)} training pairs, {len(test)} test pairs", flush=True)
    net = TNP.FloatNet(planes + 1, planes, a.width, a.depth)
    t0 = time.time(); hist = []; base = []
    for it in range(a.steps):
        x, y = sample(pairs, a.batch, a.patch, rng)
        hist.append(net.step(x, y, lr=1e-3 if it < 0.7 * a.steps else 3e-4)); base.append(float(np.mean(y ** 2)))
        if it % 250 == 249:
            g = 10 * np.log10(np.mean(base[-250:]) / np.mean(hist[-250:]))
            print(f"  step {it + 1}: error {np.mean(hist[-250:]) * 4096:.2f} vs doing nothing {np.mean(base[-250:]) * 4096:.2f} "
                  f"({g:+.2f} dB)  {time.time() - t0:.0f}s", flush=True)
    calib, _ = sample(pairs, 32, a.patch, rng)
    layers = net.to_int(calib)
    info = (f"BH teacher (CPU-trained, small), kind={a.kind}, base={'wavelet' if a.kind == 'image' else a.base}, "
            f"width={a.width}, depth={a.depth}, steps={a.steps}, {time.strftime('%Y-%m-%d %H:%M')}")
    mid = TNP.save_bhm(a.out, layers, planes, 1, 0 if a.kind == "image" else (1 if a.base == "h264" else 2), info)
    tn = TNP.load_bhm(a.out)
    gains = []
    test = pick_test(test, 60)          # spread over every test clip, quality and plane (Oct 22 fix)
    for o, b, q in test:
        bb = np.asarray(b[..., 0] if planes == 1 else b); oo = np.asarray(o[..., 0] if planes == 1 else o)
        gains.append(psnr(oo, tn.apply(bb, q)) - psnr(oo, bb))
    print(f"saved {a.out} (id {mid[:16]}...): held-back test {np.mean(gains):+.2f} dB "
          f"(min {np.min(gains):+.2f}, max {np.max(gains):+.2f}, {len(gains)} items)")
    for line in test_table(test, gains):
        print(line)


if __name__ == "__main__":
    main()
