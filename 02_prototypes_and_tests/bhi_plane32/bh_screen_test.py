#!/usr/bin/env python3
"""
bh_screen_test.py - BH for screens: give the computer MEANING instead of drawing shapes.

Every 8x8 block of the screen is ONE of these (checked in this order), or SPLIT into four 4x4 pieces
that each pick one (letters don't line up with the 8-pixel grid, so small pieces find more copies):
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

FLAT, COPY, PALETTE, PIXELS, SPLIT = range(5)
B = 8
RECENT = 32          # recent-colors list (move-to-front)
DCACHE = 16          # recent copy distances


MODEMAP = np.zeros((2048, 2048), np.int8)       # what each pixel was sent as (for the picture)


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
    stats = [0] * 9                     # 8x8: flat copy palette pixels split | 4x4: flat copy palette pixels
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

    done = np.zeros((H, W), bool)
    added = {8: set(), 4: set()}
    windows = {8: {}, 4: {}}

    def refresh(y0, x0, h, w):
        """Register every 8x8 and 4x4 window that just became fully decoded."""
        done[y0:y0 + h, x0:x0 + w] = True
        for S in (8, 4):
            for y in range(max(0, y0 - S + 1), min(H - S, y0 + h - 1) + 1):
                for x in range(max(0, x0 - S + 1), min(W - S, x0 + w - 1) + 1):
                    if (y, x) not in added[S] and done[y:y + S, x:x + S].all():
                        added[S].add((y, x))
                        lst = windows[S].setdefault(out[y:y + S, x:x + S].astype(np.uint8).tobytes(), [])
                        lst.append((y, x))
                        if len(lst) > 8:
                            lst.pop(0)

    def find(S, blk, y0, x0):
        cands = windows[S].get(blk.astype(np.uint8).tobytes())
        if not cands:
            return None
        ds = [(y0 - y, x0 - x) for y, x in cands]
        return next((d for d in ds if d in dcache), ds[-1])

    def code_copy(S, y0, x0, src):
        i = dcache.index(src) if enc and src in dcache else DCACHE
        i = sym(m.get(("di", S), DCACHE + 1), i if enc else None)
        if i == DCACHE:
            off = 512 if W <= 512 else 2048            # pointer range grows with the screen
            dys = src[0] + 8 if enc else None          # a 4x4 piece can copy from slightly BELOW (left block)
            dy = sym(m.get(("dyh",), max(136, (H + 16) // 4 + 1)), dys >> 2 if enc else None) * 4
            dy += sym(m.get(("dyl",), 4), dys & 3 if enc else None) - 8
            dxs = src[1] + off if enc else None
            dx = sym(m.get(("dxh",), 2 * off // 4), dxs >> 2 if enc else None) * 4
            dx += sym(m.get(("dxl",), 4), dxs & 3 if enc else None)
            d = (dy, dx - off)
        else:
            d = dcache[i]
        if d in dcache:
            dcache.remove(d)
        dcache.insert(0, d)
        dcache[:] = dcache[:DCACHE]
        out[y0:y0 + S, x0:x0 + S] = out[y0 - d[0]:y0 - d[0] + S, x0 - d[1]:x0 - d[1] + S]

    def code_palette(S, y0, x0, blk):
        pal_vals = list(np.unique(blk)) if enc else None
        k = sym(m.get(("k", S), 7), len(pal_vals) - 2 if enc else None) + 2
        pal = [color(("pal", j), int(pal_vals[j]) if enc else None) for j in range(k)]
        idx = {v: j for j, v in enumerate(pal)}
        for yy in range(S):
            for xx in range(S):
                y, x = y0 + yy, x0 + xx
                left = idx.get(int(out[y, x - 1]), k) if x > 0 else k
                up = idx.get(int(out[y - 1, x]), k) if y > 0 else k
                j = sym(m.get(("pi", k, left, up), k), idx[int(blk[yy, xx])] if enc else None)
                out[y, x] = pal[j]

    def code_pixels(S, y0, x0, blk):
        for yy in range(S):
            for xx in range(S):
                y, x = y0 + yy, x0 + xx
                a = int(out[y, x - 1]) if x > 0 else (int(out[y - 1, x]) if y > 0 else 128)
                b = int(out[y - 1, x]) if y > 0 else a
                c = int(out[y - 1, x - 1]) if x > 0 and y > 0 else b
                g = med(a, b, c)
                act = abs(a - c) + abs(b - c)
                ctx = 0 if act < 4 else 1 if act < 16 else 2 if act < 48 else 3
                r = sym(m.get(("res", ctx), 256), (int(blk[yy, xx]) - g) & 255 if enc else None)
                out[y, x] = (g + r) & 255

    def choose(S, blk, y0, x0):
        vals = np.unique(blk)
        if len(vals) == 1:
            return FLAT, None
        src = find(S, blk, y0, x0)
        if src is not None:
            return COPY, src
        return (PALETTE if len(vals) <= 8 else PIXELS), None

    def code_block(S, y0, x0, mode, src, prev):
        blk = img[y0:y0 + S, x0:x0 + S] if enc else None
        mode = sym(m.get(("mode", S, prev), 5 if S == 8 else 4), mode)
        MODEMAP[y0:y0 + S, x0:x0 + S] = mode
        if mode == FLAT:
            out[y0:y0 + S, x0:x0 + S] = color(("flat", S), int(blk[0, 0]) if enc else None)
        elif mode == COPY:
            code_copy(S, y0, x0, src)
        elif mode == PALETTE:
            code_palette(S, y0, x0, blk)
        elif mode == PIXELS:
            code_pixels(S, y0, x0, blk)
        return mode

    prev_mode, prev4 = 0, 0
    for by in range(0, H, B):
        for bx in range(0, W, B):
            mode, src = (None, None)
            if enc:
                blk = img[by:by + B, bx:bx + B]
                mode, src = choose(B, blk, by, bx)
                if mode in (PALETTE, PIXELS):                 # letters off the grid: try 4x4 pieces
                    good = sum(choose(4, img[by + dy:by + dy + 4, bx + dx:bx + dx + 4], by + dy, bx + dx)[0]
                               in (FLAT, COPY) for dy in (0, 4) for dx in (0, 4))
                    if good >= 2:
                        mode = SPLIT
            mode = code_block(B, by, bx, mode, src, prev_mode) if mode != SPLIT or not enc else \
                sym(m.get(("mode", B, prev_mode), 5), SPLIT)
            prev_mode = mode
            stats[mode] += 1
            if mode == SPLIT:
                for dy in (0, 4):
                    for dx in (0, 4):
                        y0, x0 = by + dy, bx + dx
                        m4, s4 = choose(4, img[y0:y0 + 4, x0:x0 + 4], y0, x0) if enc else (None, None)
                        prev4 = code_block(4, y0, x0, m4, s4, prev4)
                        stats[5 + prev4] += 1
                        refresh(y0, x0, 4, 4)
            else:
                refresh(by, bx, B, B)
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
        modemap = MODEMAP[:img.shape[0], :img.shape[1]].copy()
        assert np.array_equal(dec, img), "encoder is not exact"
        assert np.array_equal(decode(stream, *img.shape), img), "decoder disagrees"
        n = len(stream)
        png = len(save(img, "PNG", optimize=True)[0])
        webp = len(save(img, "WEBP", lossless=True, quality=100, method=6)[0])
        avif = len(save(img, "AVIF", quality=100)[0])
        tot, t4 = sum(stats[:5]), max(1, sum(stats[5:]))
        lines.append(f"{name}: 8x8 blocks  flat {stats[0] / tot:.0%}  copy {stats[1] / tot:.0%}  "
                     f"palette {stats[2] / tot:.0%}  pixels {stats[3] / tot:.0%}  split {stats[4] / tot:.0%}"
                     f"  | 4x4 pieces: flat {stats[5] / t4:.0%}  copy {stats[6] / t4:.0%}  "
                     f"palette {stats[7] / t4:.0%}  pixels {stats[8] / t4:.0%}")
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
        pics[name] = (img, [(f"BH {n:,} B (exact)", dec)] + lossy, modemap)
    lines += ["BH vs it: below 1.00x = BH is smaller.  worst pixel = biggest error on one pixel (0-255).",
              f"({time.time() - t0:.0f} s)"]
    open("bh_screen_results.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    np.save("screen_pics.npy", np.array([pics], dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
