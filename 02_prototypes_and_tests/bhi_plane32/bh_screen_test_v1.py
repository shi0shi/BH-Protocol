#!/usr/bin/env python3
"""
bh_screen_test.py - BH for screens: give the computer MEANING instead of drawing shapes.

Every 8x8 block of the screen is ONE of these (checked in this order):
    FLAT     one color                    -> "color #3 from the recent colors"
    COPY     exactly like a block already sent (a letter seen before) -> "copy from there"
    PALETTE  only a few shades (2-8)      -> the shades once, then a tiny number per pixel
    PIXELS   anything else                -> guess each pixel from its neighbors, send the miss
Everything is EXACT (blurry but true -> here: not even blurry). The picture is its own library.
Every symbol goes through an adaptive "Morse" coder (common things get fewer bits).

Rivals on the same grayscale screens: PNG, WebP lossless, AVIF lossless (all exact), and AVIF/JPEG
squeezed down to BH's size (not exact) to see how they look at that size.
"""
import io
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/claude")
from bhg_v3_photo import Coder, Model          # the adaptive arithmetic coder from the BHI work

FLAT, COPY, PALETTE, PIXELS = range(4)
B = 8
RECENT = 32          # recent-colors list (move-to-front)
DCACHE = 16          # recent copy distances


class Models(dict):
    def get(self, key, n):
        if key not in self:
            self[key] = Model(n)
        return self[key]


def med(a, b, c):
    """LOCO-I guess: left a, above b, above-left c."""
    if c >= max(a, b):
        return min(a, b)
    if c <= min(a, b):
        return max(a, b)
    return a + b - c


def codec(coder, H, W, img=None):
    enc = img is not None
    out = np.zeros((H, W), np.int32)
    m = Models()
    recent = list(range(0, 256, 8))[:RECENT]
    dcache = [(0, -B)] * DCACHE
    windows = {}                      # 8x8 window bytes -> list of (y, x) already decoded
    added_upto = -1                   # window rows (top y) added for the "above" area
    stats = [0, 0, 0, 0]
    sym = lambda model, s=None: coder.symbol(model, None if s is None else int(s))

    def color(ctx, v=None):
        """A color: index in the recent list, or escape + raw value. Updates move-to-front."""
        i = recent.index(v) if enc and v in recent else RECENT
        i = sym(m.get(("ci", ctx), RECENT + 1), i if enc else None)
        if i == RECENT:
            v = sym(m.get(("craw",), 256), v if enc else None)
        else:
            v = recent[i]
        if v in recent:
            recent.remove(v)
        recent.insert(0, v)
        recent[:] = recent[:RECENT]
        return v

    added = set()

    def add_window(y, x):
        if (y, x) in added:
            return
        added.add((y, x))
        k = out[y:y + B, x:x + B].astype(np.uint8).tobytes()
        lst = windows.setdefault(k, [])
        lst.append((y, x))
        if len(lst) > 8:
            lst.pop(0)

    prev_mode = 0
    for by in range(0, H, B):
        # windows fully above this block row become usable
        for y in range(added_upto + 1, by - B + 1):
            for x in range(0, W - B + 1):
                add_window(y, x)
        added_upto = max(added_upto, by - B)
        for bx in range(0, W, B):
            # windows overlapping this block row, ending left of this block
            if bx >= B:
                for y in range(max(0, by - B + 1), by + 1):
                    if y + B <= H:
                        for x in range(max(0, bx - 2 * B + 1), bx - B + 1):
                            add_window(y, x)
            blk = img[by:by + B, bx:bx + B] if enc else None
            mode = None
            if enc:
                vals = np.unique(blk)
                src = None
                if len(vals) == 1:
                    mode = FLAT
                else:
                    cands = windows.get(blk.astype(np.uint8).tobytes())
                    if cands:
                        ds = [(by - y, bx - x) for y, x in cands]
                        src = next((d for d in ds if d in dcache), ds[-1])
                        mode = COPY
                    elif len(vals) <= 8:
                        mode = PALETTE
                    else:
                        mode = PIXELS
            mode = sym(m.get(("mode", prev_mode), 4), mode)
            prev_mode = mode
            stats[mode] += 1
            if mode == FLAT:
                v = color("flat", int(blk[0, 0]) if enc else None)
                out[by:by + B, bx:bx + B] = v
            elif mode == COPY:
                i = dcache.index(src) if enc and src in dcache else DCACHE
                i = sym(m.get(("di",), DCACHE + 1), i if enc else None)
                if i == DCACHE:
                    dy = sym(m.get(("dyh",), 64), src[0] >> 3 if enc else None) * 8
                    dy += sym(m.get(("dyl",), 8), src[0] & 7 if enc else None)
                    dxs = src[1] + 512 if enc else None
                    dx = sym(m.get(("dxh",), 128), dxs >> 3 if enc else None) * 8
                    dx += sym(m.get(("dxl",), 8), dxs & 7 if enc else None)
                    d = (dy, dx - 512)
                else:
                    d = dcache[i]
                if d in dcache:
                    dcache.remove(d)
                dcache.insert(0, d)
                dcache[:] = dcache[:DCACHE]
                out[by:by + B, bx:bx + B] = out[by - d[0]:by - d[0] + B, bx - d[1]:bx - d[1] + B]
            elif mode == PALETTE:
                pal_vals = list(np.unique(blk)) if enc else None
                k = sym(m.get(("k",), 7), len(pal_vals) - 2 if enc else None) + 2
                pal = [color(("pal", j), int(pal_vals[j]) if enc else None) for j in range(k)]
                idx = {v: j for j, v in enumerate(pal)}
                for yy in range(B):
                    for xx in range(B):
                        y, x = by + yy, bx + xx
                        left = idx.get(int(out[y, x - 1]), k) if x > 0 else k
                        up = idx.get(int(out[y - 1, x]), k) if y > 0 else k
                        j = sym(m.get(("pi", k, left, up), k), idx[int(blk[yy, xx])] if enc else None)
                        out[y, x] = pal[j]
            else:
                for yy in range(B):
                    for xx in range(B):
                        y, x = by + yy, bx + xx
                        a = int(out[y, x - 1]) if x > 0 else (int(out[y - 1, x]) if y > 0 else 128)
                        b = int(out[y - 1, x]) if y > 0 else a
                        c = int(out[y - 1, x - 1]) if x > 0 and y > 0 else b
                        g = med(a, b, c)
                        act = abs(a - c) + abs(b - c)
                        ctx = 0 if act < 4 else 1 if act < 16 else 2 if act < 48 else 3
                        r = sym(m.get(("res", ctx), 256), (int(blk[yy, xx]) - g) & 255 if enc else None)
                        out[y, x] = (g + r) & 255
    return out.astype(np.uint8), stats


def encode(img):
    c = Coder()
    H, W = img.shape
    dec, stats = codec(c, H, W, img.astype(np.int32))
    return c.finish(), dec, stats


def decode(stream, H, W):
    c = Coder(np.unpackbits(np.frombuffer(stream, np.uint8)))
    return codec(c, H, W)[0]


# ------------------------------------------------------------------ rivals
def save(img, fmt, **kw):
    buf = io.BytesIO()
    src = Image.fromarray(img) if fmt in ("PNG", "WEBP", "JPEG") else Image.fromarray(np.stack([img] * 3, -1))
    src.save(buf, fmt, **kw)
    return buf.getvalue(), np.array(Image.open(io.BytesIO(buf.getvalue())).convert("L"))


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def squeezed_to(img, fmt, nbytes):
    """The best quality this format reaches at or below nbytes."""
    best = None
    for q in range(1, 100):
        data, dec = save(img, fmt, quality=q, **({"method": 6} if fmt == "WEBP" else {}))
        if len(data) <= nbytes and (best is None or len(data) > best[0]):
            best = (len(data), dec, q)
    return best


def screens():
    code = np.array(Image.open("screen_code.png").convert("L"))[0:512, 160:672]
    doc = np.array(Image.open("screen_doc.png").convert("L"))[0:512, 0:512]
    return {"code editor (dark)": code, "document (light)": doc}


def main():
    t0 = time.time()
    lines = ["BH screen coder (FLAT / COPY / PALETTE / PIXELS, exact) vs the exact rivals   (grayscale 512x512)", ""]
    pics = {}
    for name, img in screens().items():
        stream, dec, stats = encode(img)
        assert np.array_equal(dec, img), "encoder is not exact"
        assert np.array_equal(decode(stream, *img.shape), img), "decoder disagrees"
        n = len(stream)
        png = len(save(img, "PNG", optimize=True)[0])
        webp = len(save(img, "WEBP", lossless=True, quality=100, method=6)[0])
        avif = len(save(img, "AVIF", quality=100)[0])
        tot = sum(stats)
        lines.append(f"{name}: blocks  flat {stats[0] / tot:.0%}  copy {stats[1] / tot:.0%}  "
                     f"palette {stats[2] / tot:.0%}  pixels {stats[3] / tot:.0%}")
        lines.append(f"  {'EXACT (every pixel true)':<32}{'bytes':>8}   BH vs it")
        lines.append(f"  {'BH screen coder':<32}{n:>8,}")
        for rn, rb in (("PNG", png), ("WebP lossless", webp), ("AVIF lossless", avif)):
            lines.append(f"  {rn:<32}{rb:>8,}   {n / rb:.2f}x")
        lines.append(f"  {'NOT EXACT, squeezed to BH size':<32}{'bytes':>8}{'dB':>8}{'worst pixel':>13}")
        lossy = []
        for fmt in ("JPEG", "AVIF"):
            sb, sd, q = squeezed_to(img, fmt, n)
            worst = int(np.abs(sd.astype(int) - img.astype(int)).max())
            lines.append(f"  {fmt + f' (quality {q})':<32}{sb:>8,}{psnr(img, sd):>8.1f}{worst:>13}")
            lossy.append((f"{fmt} {sb:,} B (not exact)", sd))
        lines.append("")
        pics[name] = (img, [(f"BH {n:,} B (exact)", dec)] + lossy)
    lines += ["BH vs it: below 1.00x = BH is smaller.  worst pixel = biggest error on one pixel (0-255).",
              f"({time.time() - t0:.0f} s)"]
    open("bh_screen_results.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    np.save("screen_pics.npy", np.array([pics], dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
