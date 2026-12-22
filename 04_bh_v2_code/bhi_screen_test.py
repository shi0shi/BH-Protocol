#!/usr/bin/env python3
"""bhi_screen_test.py - .bhi screen mode (Oct 22, 2026): block-colour base + match memory, on real screenshots.

Pictures: 6 real browser screenshots (make_screenshots.py, Chromium, 1280 x 800: code dark, code light, notes
document, table, the BH viewer app with a photo in it, a web page with a photo), the 2 made-up screens used on Oct 21
(code, document), and the 5 photos (cat, coffee, astronaut, carpet, room) to check nothing changes there.
Compared: PNG (optimised), WebP lossless (method 6), .bhi before today (--no-screen) and .bhi with screen mode.
Every .bhi is decoded again and checked (same pixels as the encoder; worst pixel within X).

PREDICTIONS (written before running this test on the new screenshots):
  S1  screen mode never makes a file bigger than before (any picture, any X): it is only kept when it pays.
  S2  photos: the screen tools are not even tried (screen score under 0.3), files are byte-for-byte the same.
  S3  exact: screen mode beats PNG on every screen.
  S4  exact: on average within 1.25x of WebP lossless, and beats WebP lossless on at least 2 of the 8 screens.
  S5  X = 8: screen mode at least 40% smaller than before, on average over the screens.
  S6  every file decodes back to exactly the encoder's picture, worst pixel within X.
Run: python bhi_screen_test.py   -> bhi_screen_results.txt     (about 10 minutes)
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

TI = os.path.join(HERE, "..", "testimgs")
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


def pictures():
    out = []
    for n in ("code_dark", "code_light", "document", "table", "app_viewer", "web_photo"):
        out.append((n, os.path.join(TI, "screens", n + ".png"), "screen"))
    for n in ("screen_code", "screen_doc"):
        out.append(("made-up " + n[7:], os.path.join(HERE, "..", "02_prototypes_and_tests", "bhi_plane32", n + ".png"), "screen"))
    for n, sub in (("cat", 1), ("coffee", 1), ("astronaut", 1), ("carpet", 2), ("room", 2)):
        out.append((n, os.path.join(TI, n + ".png"), "photo"))
    return out


def png_size(img):
    b = io.BytesIO(); Image.fromarray(img).save(b, "PNG", optimize=True); return len(b.getvalue())


def webp_lossless(img):
    b = io.BytesIO(); Image.fromarray(img).save(b, "WEBP", lossless=True, quality=100, method=6); return len(b.getvalue())


def check(blob, rec, img, X):
    back, known, info = bhi2.decode(blob)
    ok = (back == rec).all() and known.all() and int(np.abs(back.astype(int) - img).max()) <= X
    return ok, info


def main():
    t0 = time.time()
    say(__doc__.split("Run:")[0].strip())
    say("")
    rows = []
    hdr = (f"{'picture':16s} {'score':>5s} {'PNG':>9s} {'WebP-L':>9s} {'BH before':>10s} {'BH screen':>10s} {'vs WebP-L':>9s} "
           f"| {'X=4 before':>10s} {'screen':>8s} | {'X=8 before':>10s} {'screen':>8s} | base / match")
    say("Bytes (exact = every pixel identical; X = every pixel within X/255):")
    say(hdr)
    for name, path, kind in pictures():
        img = np.array(Image.open(path).convert("RGB"))
        if name in ("carpet", "room"):
            img = np.ascontiguousarray(img[::2, ::2])
        sc = bhi2.screen_score(img)
        r = dict(name=name, kind=kind, score=sc, png=png_size(img), webp=webp_lossless(img))
        ok_all = True
        for X in (0, 4, 8):
            b0, rec0, i0 = bhi2.encode(img, X, screen=False)
            b1, rec1, i1 = bhi2.encode(img, X)
            ok0, _ = check(b0, rec0, img, X); ok1, inf = check(b1, rec1, img, X)
            ok_all &= ok0 and ok1
            r[X] = (len(b0), len(b1), i1["base_kind"] + (f"{i1['block_size']}" if i1["block_size"] else ""), i1["match"])
            if kind == "photo":
                r.setdefault("same", True); r["same"] &= b0 == b1
        r["ok"] = ok_all
        rows.append(r)
        say(f"{name:16s} {sc:5.2f} {r['png']:9,} {r['webp']:9,} {r[0][0]:10,} {r[0][1]:10,} {r[0][1] / r['webp']:8.2f}x "
            f"| {r[4][0]:10,} {r[4][1]:8,} | {r[8][0]:10,} {r[8][1]:8,} | "
            f"{r[0][2]}{'+m' if r[0][3] else ''} / {r[8][2]}{'+m' if r[8][3] else ''}")
    say("  base: none = pixel coder alone, wavelet, blocks16/blocks8 = screen base; +m = match memory used")

    S = [r for r in rows if r["kind"] == "screen"]; P = [r for r in rows if r["kind"] == "photo"]
    say("\nScreens, averages:")
    say(f"  exact: screen mode {np.mean([r[0][1] / r[0][0] for r in S]):.2f}x of before; "
        f"{np.mean([r[0][1] / r['png'] for r in S]):.2f}x of PNG; {np.mean([r[0][1] / r['webp'] for r in S]):.2f}x of WebP lossless")
    for X in (4, 8):
        say(f"  X={X}: screen mode {np.mean([r[X][1] / r[X][0] for r in S]):.2f}x of before; "
            f"{np.mean([r[X][1] / r['webp'] for r in S]):.2f}x of WebP lossless (which keeps every pixel exact)")
    say("\nVERDICTS")
    s1 = all(r[X][1] <= r[X][0] for r in rows for X in (0, 4, 8))
    say(f"  S1 never bigger than before: {'PASS' if s1 else 'FAIL'}")
    s2 = all(r["score"] < 0.3 and r.get("same") for r in P)
    say(f"  S2 photos untouched (score < 0.3, same bytes): {'PASS' if s2 else 'FAIL'} "
        f"(scores {', '.join(f'{r['score']:.2f}' for r in P)})")
    s3 = all(r[0][1] < r["png"] for r in S)
    say(f"  S3 exact beats PNG on every screen: {'PASS' if s3 else 'FAIL'}")
    avg = np.mean([r[0][1] / r["webp"] for r in S]); nb = sum(r[0][1] < r["webp"] for r in S)
    say(f"  S4 exact within 1.25x of WebP lossless on average, beats it on >= 2 screens: "
        f"{'PASS' if avg <= 1.25 and nb >= 2 else 'FAIL'} ({avg:.2f}x; beats it on {nb} of {len(S)})")
    s5 = np.mean([1 - r[8][1] / r[8][0] for r in S])
    say(f"  S5 X=8 at least 40% smaller than before on average: {'PASS' if s5 >= 0.40 else 'FAIL'} ({100 * s5:.0f}% smaller)")
    say(f"  S6 every file decodes exactly, within X: {'PASS' if all(r['ok'] for r in rows) else 'FAIL'}")
    say(f"\n(total {time.time() - t0:.0f} s)")
    open(os.path.join(HERE, "bhi_screen_results.txt"), "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
