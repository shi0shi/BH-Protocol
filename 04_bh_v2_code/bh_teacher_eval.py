#!/usr/bin/env python3
"""bh_teacher_eval.py - score a teacher you ALREADY trained, honestly, without training again (Oct 22, 2026).

Why: the Oct 21 trainer scored only the first 40 test planes (= the first test clip at its best quality) and encoded
only the first test clip. This re-scores any .bhm on every test clip, every base quality and every plane, and
prints a table. No PyTorch needed (exact numpy maths); if PyTorch + a GPU are there it is used (same pixels, faster).

USE
  python bh_teacher_eval.py models\\video_teacher.bhm --test D:\\bh\\test
  python bh_teacher_eval.py models\\video_teacher.bhm --test D:\\bh\\test --eval-codec --x 12
  python bh_teacher_eval.py models\\image_teacher.bhm --kind image --test D:\\photos_test
Use the same --size / --frames / --crfs / --base as the training run (defaults = the trainer's defaults). The test
pairs come from the same cache as training (teacher_cache), so clips already prepared are not encoded again.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bh_teacher_np as TNP   # noqa: E402
from bh_teacher_data import (VIDEO_EXT, IMAGE_EXT, list_files, build_video_pairs, build_image_pairs,  # noqa: E402
                             pick_test, test_table)


def psnr(a, b):
    m = np.mean((np.asarray(a).astype(np.float64) - b) ** 2)
    return 99.0 if m == 0 else 10 * math.log10(255 * 255 / m)


def score(net, test_pairs, count, planes, fast_apply=None):
    """Teacher gain (dB) on up to `count` test pairs spread over every clip, quality and plane.
    fast_apply(net, img, qv) may run the same integer maths on a GPU; a few results are checked against numpy."""
    test = pick_test(test_pairs, count)
    gains, checked, differ = [], 0, 0
    for i, (o, b, q) in enumerate(test):
        bb = np.asarray(b[..., 0] if planes == 1 else b); oo = np.asarray(o[..., 0] if planes == 1 else o)
        if fast_apply is not None:
            r = fast_apply(net, bb, q)
            if i % max(1, len(test) // 4) == 0:
                checked += 1
                differ += int(not np.array_equal(r, net.apply(bb, q)))
        else:
            r = net.apply(bb, q)
        gains.append(psnr(oo, r) - psnr(oo, bb))
    return test, gains, checked, differ


def report(test, gains, checked=0, differ=0):
    print(f"held-back test: teacher adds {np.mean(gains):+.2f} dB on average (min {np.min(gains):+.2f}, max {np.max(gains):+.2f}) "
          f"over {len(gains)} pictures/planes" + (f" ({checked} checked bit-for-bit against the CPU decoder)" if checked else ""))
    if differ:
        print(f"  WARNING: GPU and CPU integer results differ on {differ} of {checked} checks (please report)")
    for line in test_table(test, gains):
        print(line)


def eval_codec(kind, path, model_path, X, size=(640, 360), base="h264", crf=23):
    """Encode one held-back clip/picture with and without the teacher at the same promise X.
    Returns [bits or kbit/s without, PSNR without, with, PSNR with]."""
    t = TNP.load_bhm(model_path); t.name = os.path.basename(model_path)
    out, name = [], os.path.basename(path)
    if kind == "video":
        import bhv
        frames, fps = bhv.read_video(path, size, 120)
        for teacher in (None, t):
            blob, recs, st = bhv.encode(frames, fps, X, 1 if base == "h264" else 2, crf, 30, teacher, teacher_check=False)
            m = np.mean([np.mean((f[0].astype(np.float64) - r[0]) ** 2) for f, r in zip(frames, recs)])
            p = 10 * math.log10(255 * 255 / max(m, 1e-9))     # PSNR of the whole clip (same as bhv_compare.py)
            secs = len(frames) * fps[1] / fps[0]
            out += [8 * len(blob) / secs / 1000, p]
            print(f"  {name}: .bhv X={X} {'with' if teacher else 'without'} teacher: {out[-2]:,.0f} kbit/s, PSNR-Y {p:.2f} dB", flush=True)
    else:
        import bhi2
        from PIL import Image
        im = np.array(Image.open(path).convert("RGB"))
        for teacher in (None, t):
            blob, rec, info = bhi2.encode(im, X, teacher=teacher, teacher_check=False)
            out += [len(blob), psnr(im, rec)]
            print(f"  {name}: .bhi X={X} {'with' if teacher else 'without'} teacher: {len(blob):,} bytes, PSNR {out[-1]:.2f} dB", flush=True)
    return out


def eval_codec_all(kind, files, model_path, X, size, base, max_clips):
    ev = [f for f in files if kind == "video" or f.lower().endswith(IMAGE_EXT)][:max_clips]
    rows = [eval_codec(kind, f, model_path, X, size, base) for f in ev]
    if len(rows) > 1:
        k0 = sum(r[0] for r in rows); k1 = sum(r[2] for r in rows)
        unit = "bits" if kind == "video" else "bytes"
        print(f"  all {len(rows)} test {'clips' if kind == 'video' else 'pictures'}: {100 * (k1 / k0 - 1):+.1f}% {unit} with the teacher, "
              f"{np.mean([r[3] - r[1] for r in rows]):+.2f} dB on average")
    if kind == "video" and ev:
        print(f"  (to turn bits + dB into one number, run: python bhv_teacher_worth.py \"{ev[0]}\" --x {X} --teacher \"{model_path}\")")
    return rows


def gpu_apply():
    """The trainer's exact GPU inference, if PyTorch + CUDA are there; else None."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    dev = torch.device("cuda")

    @torch.no_grad()
    def run(net, img, qv):
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        im = img[..., None] if img.ndim == 2 else img
        H, W, C = im.shape
        x = torch.from_numpy(im.astype(np.float32) - 128).to(dev).permute(2, 0, 1)[None]
        if net.qchan:
            x = torch.cat([x, torch.full((1, 1, H, W), float(qv - 128), device=dev)], 1)
        for L in net.layers:
            Wt = torch.from_numpy(L["W"].astype(np.float32)).to(dev).permute(0, 3, 1, 2)
            cols = F.unfold(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3)
            acc = (Wt.reshape(Wt.shape[0], -1) @ cols[0]).reshape(1, -1, H, W) + torch.from_numpy(L["b"].astype(np.float32)).to(dev)[None, :, None, None]
            v = torch.floor((acc + 2 ** (L["shift"] - 1)) / 2 ** L["shift"])
            x = torch.clamp(v, 0, 255) if L["relu"] else torch.clamp(v, -255, 255)
        out = np.clip(im.astype(np.int32) + x[0].permute(1, 2, 0).round().cpu().numpy().astype(np.int32), 0, 255).astype(np.uint8)
        return out[..., 0] if img.ndim == 2 else out
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model"); ap.add_argument("--test", required=True)
    ap.add_argument("--kind", choices=["video", "image"], default="video")
    ap.add_argument("--base", choices=["h264", "av1"], default="h264")
    ap.add_argument("--size", default="640x360"); ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--crfs", default="18,23,28,33"); ap.add_argument("--steps-img", default="6,8,11,16,22,32")
    ap.add_argument("--count", type=int, default=144)
    ap.add_argument("--eval-codec", action="store_true"); ap.add_argument("--x", type=int, default=12)
    ap.add_argument("--eval-clips", type=int, default=5)
    ap.add_argument("--cpu", action="store_true", help="numpy only, even if a GPU is there")
    a = ap.parse_args()
    net = TNP.load_bhm(a.model)
    print(f"model {os.path.basename(a.model)}  id {net.model_id[:16]}...  {net.info}")
    cache = os.path.join(HERE, "teacher_cache"); os.makedirs(cache, exist_ok=True)
    size = tuple(int(v) for v in a.size.lower().split("x"))
    exts = VIDEO_EXT if a.kind == "video" else IMAGE_EXT + VIDEO_EXT
    files = list_files(a.test, exts)
    if not files:
        sys.exit(f"nothing found in {a.test}")
    t0 = time.time()
    if a.kind == "video":
        pairs = build_video_pairs(files, size, a.frames, [int(v) for v in a.crfs.split(",")], a.base, cache)
        planes = 1
    else:
        pairs = build_image_pairs(files, [float(v) for v in a.steps_img.split(",")], cache, 1600)
        planes = 3
    fast = None if a.cpu else gpu_apply()
    print(f"scoring {min(a.count, len(pairs))} of {len(pairs)} test pairs on the {'GPU' if fast else 'CPU (numpy, exact)'} ...", flush=True)
    test, gains, checked, differ = score(net, pairs, a.count, planes, fast)
    report(test, gains, checked, differ)
    print(f"  ({time.time() - t0:.0f} s)")
    if a.eval_codec:
        eval_codec_all(a.kind, files, a.model, a.x, size, a.base, a.eval_clips)


if __name__ == "__main__":
    import bh_logtee
    bh_logtee.start("bh_teacher_eval")
    main()
