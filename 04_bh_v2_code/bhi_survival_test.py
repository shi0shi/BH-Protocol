#!/usr/bin/env python3
"""bhi_survival_test.py - job 3 (Oct 21 evening): the survival dial for the BASE picture.

Before: a .bhi v2 file whose BASE chunk is damaged is refused (never wrong, but nothing to show), and a lost fix-up
strip is shown grey. The base is ~95% of the file, so almost any damage meant "no picture".
Now (--levels): the base is cut into one chunk per wavelet level (coarsest first, each with its own CRC). A lost
level -> the coarser levels are shown, blurry but true, with the encoder's measured worst pixel (whole picture, and
per 32x32 area for the two most likely losses). A lost fix-up strip -> the base is shown there with its bound.
(--survive = --levels + --strips 64.)

PREDICTIONS (written before running):
  S1  Cost: --levels costs under 1% more bytes on the two 540x960 frames, under 3% on the small pictures;
      --survive (levels + strips) under 2% / 4%.
  S2  Never wrong: in every damage case, 0 pixels are outside the bound the decoder states.
  S3  Losing only the finest level still shows PSNR >= 30 dB on every picture (X = 8).
  S4  One random damaged byte: the old file shows a picture in <= 10% of the cases; the --survive file shows a true
      picture (exact strip, promise or stated bound) in >= 95% of the cases.
Run: python bhi_survival_test.py   -> bhi_survival_results.txt, bhi_survival_view.png
"""
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhi2  # noqa: E402

OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255 * 255 / m)


def pictures():
    t = os.path.join(HERE, "..", "testimgs")
    out = []
    for name, fn, sub in [("cat", "cat.png", 1), ("coffee", "coffee.png", 1), ("astronaut", "astronaut.png", 1),
                          ("carpet frame", "carpet.png", 2), ("room frame", "room.png", 2)]:
        out.append((name, np.ascontiguousarray(np.array(Image.open(os.path.join(t, fn)).convert("RGB"))[::sub, ::sub])))
    return out


def check_bounds(img, rec, known, info, X):
    """Count pixels outside what the decoder claims. known 1: within X; 2: within bound (per tile if given)."""
    err = np.abs(rec.astype(np.int16) - img).max(axis=2)
    wrong = 0
    if X is not None:
        wrong += int(((known == 1) & (err > X)).sum())
    if (known == 2).any():
        if info.get("bound_tiles") is not None:
            T = bhi2.TILE
            lim = np.kron(info["bound_tiles"], np.ones((T, T), np.int32))[:img.shape[0], :img.shape[1]]
        else:
            lim = np.full(err.shape, info["bound"])
        wrong += int(((known == 2) & (err > lim)).sum())
    return wrong


def damage(blob, pos):
    b = bytearray(blob)
    b[pos] ^= 0x5A
    return bytes(b)


def main():
    say(__doc__.split("Run:")[0].strip())
    t0 = time.time()
    X = 8
    rng = np.random.default_rng(5)
    costs, s2_wrong, s3_ok, shown_old, shown_new, ntr = [], 0, True, 0, 0, 0
    view = None
    for name, img in pictures():
        say(f"\n=== {name} ({img.shape[1]}x{img.shape[0]}), promise X = {X} ===")
        plain, rec, _ = bhi2.encode(img, X)
        lev, rec_l, _ = bhi2.encode(img, X, levels_split=True)
        surv, rec_s, _ = bhi2.encode(img, X, levels_split=True, strips=64)
        assert (rec == rec_l).all() and (rec == rec_s).all()
        cl, cs = 100 * (len(lev) / len(plain) - 1), 100 * (len(surv) / len(plain) - 1)
        costs.append((name, img.shape[0] * img.shape[1], cl, cs))
        say(f" bytes: plain {len(plain):,} | --levels {len(lev):,} ({cl:+.2f}%) | --survive {len(surv):,} ({cs:+.2f}%)")
        # every level lost in turn (and all finer ones with it)
        chunks, _ = bhi2.read_chunks(surv)
        say(f" {'levels received':>16s} {'PSNR':>7s} {'whole-picture bound':>20s} {'median 32x32 bound':>19s} {'wrong':>6s}")
        for k in range(6, 0, -1):
            out = bytearray(surv[:8])
            for kind, data, ok in chunks:
                if kind == "BLVL" and data[0] >= k:
                    continue
                out += bhi2._chunk(kind, data)
            try:
                r, known, info = bhi2.decode(bytes(out))
            except ValueError as e:
                say(f" {k:>12d} of 6 refused: {e}")
                continue
            w = check_bounds(img, r, known, info, X)
            s2_wrong += w
            q = psnr(img, r)
            if k == 6:
                say(f" {'all 6':>16s} {q:7.2f} {'within ' + str(X) + ' (promise)':>20s} {'-':>19s} {w:6d}")
            else:
                tb = info.get("bound_tiles")
                med = f"{int(np.median(tb))}" if tb is not None else "-"
                say(f" {k:>11d} of 6 {q:7.2f} {info['bound']:>20d} {med:>19s} {w:6d}")
                if k == 5 and q < 30:
                    s3_ok = False
                if k == 5 and name == "carpet frame":
                    view = (img, r, info, rec)
        # a lost fix-up strip
        out = bytearray(surv[:8]); dropped = False
        for kind, data, ok in chunks:
            if kind == "STRP" and not dropped and data[:2] == b"\x00\x02":
                dropped = True
                continue
            out += bhi2._chunk(kind, data)
        r, known, info = bhi2.decode(bytes(out))
        w = check_bounds(img, r, known, info, X); s2_wrong += w
        say(f" fix-up strip 2 lost: {info.get('status')}; grey pixels {(known == 0).sum()}; wrong {w}")
        # one random damaged byte, many times: old file vs survival file
        trials = 150
        so = sn = 0
        for _ in range(trials):
            for which, blob in (("old", plain), ("new", surv)):
                pos = int(rng.integers(8, len(blob)))
                try:
                    r, known, info = bhi2.decode(damage(blob, pos))
                    w = check_bounds(img, r, known, info, X)
                    s2_wrong += w
                    shown = (known > 0).mean() > 0.5
                except ValueError:
                    shown = False
                if which == "old":
                    so += shown
                else:
                    sn += shown
        ntr += trials; shown_old += so; shown_new += sn
        say(f" one random damaged byte, {trials} tries: old file shows a picture {100 * so / trials:.0f}% of the time, "
            f"--survive file {100 * sn / trials:.0f}%")
    say("\nVERDICTS")
    big = [c for c in costs if c[1] >= 500000]; small = [c for c in costs if c[1] < 500000]
    ok1 = all(c[2] < 1 for c in big) and all(c[2] < 3 for c in small) and all(c[3] < 2 for c in big) and all(c[3] < 4 for c in small)
    say(f"  S1 cost: {'PASS' if ok1 else 'FAIL'} (--levels: big {', '.join(f'{c[2]:+.2f}%' for c in big)}; small "
        f"{', '.join(f'{c[2]:+.2f}%' for c in small)}; --survive: big {', '.join(f'{c[3]:+.2f}%' for c in big)}; small "
        f"{', '.join(f'{c[3]:+.2f}%' for c in small)})")
    say(f"  S2 never wrong: {'PASS' if s2_wrong == 0 else 'FAIL'} ({s2_wrong} pixels outside their stated bound)")
    say(f"  S3 finest level lost still >= 30 dB: {'PASS' if s3_ok else 'FAIL'}")
    po, pn = 100 * shown_old / ntr, 100 * shown_new / ntr
    say(f"  S4 random damage: {'PASS' if po <= 10 and pn >= 95 else 'FAIL'} (old shows a picture {po:.0f}%, --survive {pn:.0f}%)")
    say(f"\n(time {time.time() - t0:.0f}s)")
    open(os.path.join(HERE, "bhi_survival_results.txt"), "w").write("\n".join(OUT) + "\n")
    if view:
        draw(view)


def draw(view):
    img, part, info, full = view
    from PIL import ImageDraw, ImageFont
    h, w = img.shape[:2]
    y0, x0, s = h // 2 - 120, w // 2 - 120, 240
    crops = [img[y0:y0 + s, x0:x0 + s], full[y0:y0 + s, x0:x0 + s], part[y0:y0 + s, x0:x0 + s]]
    tb = info["bound_tiles"]
    T = bhi2.TILE
    heat = np.kron(np.minimum(tb, 64) * 4, np.ones((T, T)))[:h, :w][y0:y0 + s, x0:x0 + s]
    hm = np.stack([np.clip(heat, 0, 255), np.clip(255 - heat, 0, 255), np.full(heat.shape, 60)], -1).astype(np.uint8)
    crops.append(hm)
    pad = 10
    W = 4 * s * 2 + 5 * pad
    canvas = Image.new("RGB", (W, s * 2 + 60), "white")
    for i, c in enumerate(crops):
        canvas.paste(Image.fromarray(c).resize((2 * s, 2 * s), Image.NEAREST), (pad + i * (2 * s + pad), 50))
    d = ImageDraw.Draw(canvas)
    try:
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except OSError:
        f = None
    labels = ["original", "everything arrived (within 8)", f"finest level LOST: blurry, within {info['bound']}",
              "bound per 32x32 area (green = tight)"]
    for i, t in enumerate(labels):
        d.text((pad + i * (2 * s + pad), 15), t, fill="black", font=f)
    canvas.save(os.path.join(HERE, "bhi_survival_view.png"))


if __name__ == "__main__":
    main()
