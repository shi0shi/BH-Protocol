#!/usr/bin/env python3
"""bhi_savings_test.py - Shio's question (Oct 21): how much SMALLER is BH at the SAME picture quality?
(The other report fixes the size and compares quality; this one fixes the quality and compares size.)

For each picture, every format makes files at many quality settings; then we read off how many bytes each needs to
reach the same average quality (PSNR 36 = "good enough", 40 = "high", 44 = "very high, close to the original").
  BH quality   = .bhi v2 base only (wavelet, no promise layer; the file states its measured worst pixel)
  BH promise   = .bhi v2 with a promise X (every pixel within X)
Sizes are shown relative to BH quality: 1.30x means that format needs 30% more bytes for the same quality.
Run: python bhi_savings_test.py <folder with test pictures>   -> bhi_savings_results.txt
"""
import io
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhi2  # noqa: E402

TARGETS = (36.0, 40.0, 44.0)


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255 * 255 / m)


def std(fmt, img, q):
    b = io.BytesIO(); im = Image.fromarray(img)
    if fmt == "JPEG":
        im.save(b, "JPEG", quality=q)
    elif fmt == "WebP":
        im.save(b, "WEBP", quality=q, method=6)
    else:
        im.save(b, "AVIF", quality=q, speed=6, subsampling="4:4:4")
    return len(b.getvalue()), np.array(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))


def curve(img, fmt):
    pts = []
    if fmt == "BH quality":
        for d in (1.5, 2, 3, 4, 5.5, 7.5, 10, 14, 20, 28, 40):
            blob, rec, _ = bhi2.encode(img, None, quality=d); pts.append((len(blob), psnr(img, rec)))
    elif fmt == "BH promise":
        for X in (1, 2, 3, 4, 6, 8, 11, 16, 22, 32):
            blob, rec, _ = bhi2.encode(img, X); pts.append((len(blob), psnr(img, rec)))
    else:
        for q in (10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 93, 95, 97, 99):
            pts.append(std(fmt, img, q))
            pts[-1] = (pts[-1][0], psnr(img, pts[-1][1]))
    pts.sort(key=lambda p: p[1])
    return pts


def bytes_at(pts, target):
    """bytes needed for a PSNR target (straight line between neighbouring points, on log bytes); None if out of reach."""
    ps = [p[1] for p in pts]; ls = [np.log(p[0]) for p in pts]
    if target < ps[0] or target > ps[-1]:
        return None
    return float(np.exp(np.interp(target, ps, ls)))


def main(argv):
    folder = argv[0] if argv else os.path.join(HERE, "..", "testimgs")
    pics = [("cat", "cat.png", None), ("coffee", "coffee.png", None), ("astronaut", "astronaut.png", None),
            ("carpet frame", "carpet.png", 2), ("room frame", "room.png", 2)]
    fmts = ("BH quality", "BH promise", "JPEG", "WebP", "AVIF 4:4:4")
    lines = [__doc__.strip().split("Run:")[0].strip(), ""]
    ratios = {(f, t): [] for f in fmts for t in TARGETS}
    for name, fn, sub in pics:
        img = np.array(Image.open(os.path.join(folder, fn)).convert("RGB"))
        if sub:
            img = np.ascontiguousarray(img[::sub, ::sub])
        cur = {f: curve(img, f) for f in fmts}
        lines.append(f"{name} ({img.shape[1]}x{img.shape[0]}):")
        for t in TARGETS:
            base = bytes_at(cur["BH quality"], t)
            row = []
            for f in fmts:
                b = bytes_at(cur[f], t)
                if b is None or base is None:
                    row.append(f"{f} -"); continue
                row.append(f"{f} {b / 1000:,.0f} KB ({b / base:.2f}x)")
                ratios[(f, t)].append(b / base)
            lines.append(f"  PSNR {t:.0f}: " + " | ".join(row))
        print("\n".join(lines[-4:]), flush=True)
    lines.append("\nAVERAGE size for the same quality, relative to BH quality (lower = smaller):")
    for t in TARGETS:
        lines.append(f"  PSNR {t:.0f}: " + " | ".join(
            f"{f} {np.mean(ratios[(f, t)]):.2f}x" if ratios[(f, t)] else f"{f} -" for f in fmts))
    text = "\n".join(lines)
    open(os.path.join(HERE, "bhi_savings_results.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
