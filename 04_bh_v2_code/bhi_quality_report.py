#!/usr/bin/env python3
"""bhi_quality_report.py - how good is .bhi v2 with every photo idea combined? (Oct 21, 2026)

For each picture and each promise X:
  SAME SIZE    : JPEG / WebP / AVIF squeezed to the .bhi file's size -> average quality (PSNR, SSIM),
                 worst pixel, and how many pixels break the promise X
  SAME PROMISE : how big JPEG / AVIF have to be so that no pixel is more than X off (WebP can't do colour
                 without halving it, so it usually can't keep a small promise at all)
  IDEAS        : what each idea adds, one at a time (old v1 -> better guess -> wavelet base + fix-up -> teacher -> grain)
Scores: PSNR (dB, higher = closer on average), SSIM (1 = same structure), WORST (worst pixel, 0-255),
BLOCKY (jump across 8x8 borders / jump inside blocks; 1.0 = no grid), DETAIL (texture vs original, 100% = same).
Run:  python bhi_quality_report.py [--teacher models/x.bhm] [--fast]
Makes bhi_quality_results.txt and bhi_quality_view.png
"""
import io
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhi2  # noqa: E402
import bhcore as B  # noqa: E402
import bh_grain as G  # noqa: E402
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim  # noqa: E402


def blocky(img):
    y = G.luma(img).astype(float)
    dx = np.abs(np.diff(y, axis=1)); dy = np.abs(np.diff(y, axis=0))
    bx = dx[:, 7::8].mean(); by = dy[7::8, :].mean()
    ix = np.delete(dx, np.s_[7::8], axis=1).mean(); iy = np.delete(dy, np.s_[7::8], axis=0).mean()
    return (bx + by) / (ix + iy)


def scores(orig, img, X=None):
    worst = int(np.abs(img.astype(int) - orig).max())
    s = dict(psnr=psnr(orig, img), ssim=ssim(orig, img, channel_axis=2 if orig.ndim == 3 else None),
             worst=worst, blocky=blocky(img), detail=100 * G.detail(img) / max(G.detail(orig), 1e-9))
    if X is not None:
        s["over"] = 100 * float((np.abs(img.astype(int) - orig).reshape(orig.shape[0], orig.shape[1], -1).max(2) > X).mean())
    return s


def codec(fmt, img, q):
    b = io.BytesIO(); im = Image.fromarray(img)
    if fmt == "JPEG":
        im.save(b, "JPEG", quality=q, subsampling=0 if q >= 0 else 2)
    elif fmt == "JPEG420":
        im.save(b, "JPEG", quality=q)
    elif fmt == "WebP":
        im.save(b, "WEBP", quality=q, method=6)
    elif fmt == "AVIF":
        im.save(b, "AVIF", quality=q, speed=6, subsampling="4:4:4")
    data = b.getvalue()
    return len(data), np.array(Image.open(io.BytesIO(data)).convert("RGB" if img.ndim == 3 else "L"))


def at_size(fmt, img, nbytes):
    lo, hi, best = 1, 100, None
    while lo <= hi:
        q = (lo + hi) // 2; n, r = codec(fmt, img, q)
        if n <= nbytes:
            best = (q, n, r); lo = q + 1
        else:
            hi = q - 1
    if best is None:
        n, r = codec(fmt, img, 1); best = (1, n, r)
    return best


def at_promise(fmt, img, X):
    """smallest quality whose worst pixel is within X (None if even quality 100 can't)."""
    n, r = codec(fmt, img, 100)
    if np.abs(r.astype(int) - img).max() > X:
        return None
    lo, hi, best = 1, 100, (100, n, r)
    while lo <= hi:
        q = (lo + hi) // 2; n, r = codec(fmt, img, q)
        if np.abs(r.astype(int) - img).max() <= X:
            best = (q, n, r); hi = q - 1
        else:
            lo = q + 1
    return best


def main(argv):
    teacher = None
    if "--teacher" in argv:
        import bh_teacher_np as T
        teacher = T.load_bhm(argv[argv.index("--teacher") + 1]); teacher.name = os.path.basename(argv[argv.index("--teacher") + 1])
    fast = "--fast" in argv
    tdir = os.path.join(HERE, "..", "testimgs")
    pics = [("Cat", "cat.png", None), ("Coffee", "coffee.png", None), ("Astronaut", "astronaut.png", None),
            ("Your carpet frame (half size)", "carpet.png", 2), ("Your room frame (half size)", "room.png", 2)]
    if fast:
        pics = pics[:1]
    Xs = (4, 8, 16)
    lines = [__doc__.strip().split("Run:")[0].strip(), ""]
    view = {}
    for title, fn, sub in pics:
        img = np.array(Image.open(os.path.join(tdir, fn)).convert("RGB"))
        if sub:
            img = np.ascontiguousarray(img[::sub, ::sub])
        npx = img.shape[0] * img.shape[1]
        lines.append(f"\n=== {title} ({img.shape[1]}x{img.shape[0]}) ===")
        for X in Xs:
            t = time.time()
            blob, rec, info = bhi2.encode(img, X)
            enc_t = time.time() - t
            sblob, srec, sinfo = bhi2.encode(img, X, smallest=True)
            d, known, _ = bhi2.decode(blob)
            assert (d == rec).all()
            n = len(blob)
            lines.append(f"\n Promise X={X}: .bhi v2 = {n:,} bytes ({8 * n / npx:.2f} bits/pixel; base {info['base']:,} + fixes "
                         f"{info['fixes']:,}; base step {info['d']}; encode {enc_t:.1f}s)")
            lines.append(f"   {'SAME SIZE':12s} {'bytes':>9s} {'PSNR':>7s} {'SSIM':>6s} {'WORST':>6s} {'>X px':>7s} {'BLOCKY':>7s} {'DETAIL':>7s}")
            s = scores(img, rec, X)
            lines.append(f"   {'.bhi v2':12s} {n:9,d} {s['psnr']:7.2f} {s['ssim']:6.3f} {s['worst']:6d} {s['over']:6.2f}% {s['blocky']:7.2f} {s['detail']:6.0f}%")
            row = {"BH": rec}
            ss = scores(img, srec, X)
            lines.append(f"   {'.bhi smallest':12s} {len(sblob):9,d} {ss['psnr']:7.2f} {ss['ssim']:6.3f} {ss['worst']:6d} {ss['over']:6.2f}% {ss['blocky']:7.2f} {ss['detail']:6.0f}%   (--smallest: fewest bytes, same promise)")
            if X == 16:
                for lvl in (1, 2):
                    gblob, grec, ginfo = bhi2.encode(img, X, grain=lvl)
                    gs = scores(img, grec, X)
                    lines.append(f"   {'.bhi grain ' + str(lvl):12s} {len(gblob):9,d} {gs['psnr']:7.2f} {gs['ssim']:6.3f} {gs['worst']:6d} {gs['over']:6.2f}% {gs['blocky']:7.2f} {gs['detail']:6.0f}%   (looks-real, labelled; bigger file)" if lvl == 2 else
                                 f"   {'.bhi grain ' + str(lvl):12s} {len(gblob):9,d} {gs['psnr']:7.2f} {gs['ssim']:6.3f} {gs['worst']:6d} {gs['over']:6.2f}% {gs['blocky']:7.2f} {gs['detail']:6.0f}%   (looks-real, labelled)")
                    if lvl == 2:
                        row["BH+grain"] = grec
                if teacher is not None:
                    tblob, trec, tinfo = bhi2.encode(img, X, teacher=teacher)
                    ts = scores(img, trec, X)
                    lines.append(f"   {'.bhi+teacher':12s} {len(tblob):9,d} {ts['psnr']:7.2f} {ts['ssim']:6.3f} {ts['worst']:6d} {ts['over']:6.2f}% {ts['blocky']:7.2f} {ts['detail']:6.0f}%")
            for fmt in ("JPEG420", "WebP", "AVIF"):
                q, m, r = at_size(fmt, img, n)
                c = scores(img, r, X)
                nm = {"JPEG420": "JPEG", "WebP": "WebP", "AVIF": "AVIF 4:4:4"}[fmt]
                lines.append(f"   {nm:12s} {m:9,d} {c['psnr']:7.2f} {c['ssim']:6.3f} {c['worst']:6d} {c['over']:6.2f}% {c['blocky']:7.2f} {c['detail']:6.0f}%   (quality {q})")
                row[nm] = r
            # same promise
            sp = []
            for fmt in ("JPEG", "AVIF"):
                r = at_promise(fmt, img, X)
                nm = {"JPEG": "JPEG 4:4:4", "AVIF": "AVIF 4:4:4"}[fmt]
                sp.append(f"{nm} {'cannot (even at quality 100)' if r is None else f'{r[1]:,} bytes = {r[1] / n:.1f}x .bhi'}")
            ll = io.BytesIO(); Image.fromarray(img).save(ll, "WEBP", lossless=True, quality=100, method=6)
            sp.append(f"WebP {'lossless ' + format(len(ll.getvalue()), ',') + ' bytes = ' + format(len(ll.getvalue()) / n, '.1f') + 'x .bhi'}")
            lines.append("   SAME PROMISE (no pixel off by more than X): " + "; ".join(sp))
            if X == 16:
                view[title] = (img, row)
        # ideas, one at a time (X = 8)
        X = 8
        lines.append(f"\n IDEAS ONE AT A TIME (promise X={X}):")
        sys.path.insert(0, os.path.join(HERE, "..", "bhi1"))
        try:
            import bhi as bhi_v1
            v1 = len(bhi_v1.encode_array(img, X))
            lines.append(f"   1. old .bhi v1 (guess from neighbours, promise rounding, colour bond): {v1:,} bytes")
        except Exception:
            v1 = None
        st, r0 = B.pixel_encode(img, X, B.F_BOND); n0 = sum(map(len, st))
        lines.append(f"   2. + better guess (8 guessers blended, bias fix, subtract-green bond): {n0:,} bytes, PSNR {psnr(img, r0):.2f}")
        blob, rec, info = bhi2.encode(img, X)
        lines.append(f"   3. + wavelet base, promise kept by the fix-up layer: {len(blob):,} bytes, PSNR {psnr(img, rec):.2f}, "
                     f"BLOCKY {blocky(rec):.2f} (no grid to deblock)")
        st, rb = B.pixel_encode(img, X, B.F_BLOCKSKIP | B.F_BOND, base=bhi2.build_base(img, info["d"])["cur"])
        st2, rb2 = B.pixel_encode(img, X, B.F_BLOCKSKIP, base=bhi2.build_base(img, info["d"])["cur"])
        lines.append(f"      (colour bond in the fix-up layer: {sum(map(len, st)):,} vs {sum(map(len, st2)):,} bytes without)")
        if teacher is not None:
            tb, tr, ti = bhi2.encode(img, X, teacher=teacher)
            lines.append(f"   4. + teacher ({teacher.name}): {len(tb):,} bytes, PSNR {psnr(img, tr):.2f}")
        for lvl in (1, 2):
            gb, gr, gi = bhi2.encode(img, X, grain=lvl)
            lines.append(f"   5{'ab'[lvl - 1]}. + Shio grain level {lvl} (looks-real, still within {X}): {len(gb):,} bytes, DETAIL "
                         f"{100 * G.detail(gr) / G.detail(img):.0f}% (without grain {100 * G.detail(rec) / G.detail(img):.0f}%)")
        print("\n".join(lines[-12:]), flush=True)
    text = "\n".join(lines)
    open(os.path.join(HERE, "bhi_quality_results.txt"), "w").write(text + "\n")
    print(text)
    make_view(view)


def make_view(view):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in view]
    cols = ["Original", "BH", "BH+grain", "JPEG", "WebP", "AVIF 4:4:4"]  # BH+grain = grain level 2
    fig, ax = plt.subplots(len(keys), len(cols), figsize=(3.2 * len(cols), 3.4 * len(keys)), dpi=110, squeeze=False)
    crops = {"Cat": (95, 150, 96), "Coffee": (120, 260, 96), "Astronaut": (90, 200, 96)}
    for i, k in enumerate(keys):
        img, row = view[k]
        y0, x0, s = crops.get(k.split(" (")[0].split(" ")[0], (img.shape[0] // 2, img.shape[1] // 2, 96))
        for j, c in enumerate(cols):
            a = ax[i][j]
            pic = img if c == "Original" else row.get(c)
            if pic is None:
                a.axis("off"); continue
            a.imshow(pic[y0:y0 + s, x0:x0 + s], interpolation="nearest")
            if c != "Original":
                c_title = "BH + grain 2" if c == "BH+grain" else c
                worst = int(np.abs(pic.astype(int) - img).max())
                a.set_title(f"{c_title}\nPSNR {psnr(img, pic):.1f} dB, worst {worst}", fontsize=9)
            else:
                a.set_title(f"{k}\n(zoomed in)", fontsize=9)
            a.axis("off")
    fig.suptitle("Same file size as .bhi v2 with promise X=16 (BH: no pixel ever off by more than 16)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(os.path.join(HERE, "bhi_quality_view.png"))


if __name__ == "__main__":
    main(sys.argv[1:])
