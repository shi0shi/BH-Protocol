#!/usr/bin/env python3
"""selftest.py - checks that the BH v2 tools work on this computer (about 30 seconds).

  python selftest.py

Builds the C core, then for a made-up test picture: encodes and decodes every .bhi mode, checks that the decoder
gives exactly the encoder's picture and that no pixel breaks the promise, damages a strip and checks it greys out,
checks a teacher model round-trips, and (if ffmpeg is installed) a short .bhv video. Prints PASS or FAIL per check.
"""
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

fails = 0


def check(name, ok, extra=""):
    global fails
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({extra})" if extra else ""))
    fails += 0 if ok else 1


def test_picture(h=200, w=300, seed=1):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([128 + 60 * np.sin(x / 17.0) + 30 * np.cos(y / 11.0),
                    100 + 0.4 * x + 20 * np.sin((x + y) / 9.0),
                    90 + 0.5 * y + 40 * ((x // 25 + y // 25) % 2)], 2)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    t0 = time.time()
    print("1. C core")
    import bhcore as B
    try:
        B.lib(); check("bhcore built and loaded", True)
    except Exception as e:
        check("bhcore built and loaded", False, str(e)); return 1
    import bhi2
    img = test_picture()
    print("2. .bhi pictures")
    for kw in (dict(X=0), dict(X=4), dict(X=8), dict(X=16, grain=True), dict(X=16, grain=2), dict(X=8, strips=64),
               dict(X=8, smallest=True), dict(X=None, quality=12)):
        blob, rec, info = bhi2.encode(img, **kw)
        d, known, inf = bhi2.decode(blob)
        X = kw.get("X")
        worst = int(np.abs(d.astype(int) - img).max())
        ok = (d == rec).all() and known.all() and (X is None or worst <= X)
        check(f"encode/decode {kw}", ok, f"{len(blob):,} bytes, worst pixel {worst}")
    grey = np.ascontiguousarray(img[..., 1])
    blob, rec, info = bhi2.encode(grey, 6)
    d, k, _ = bhi2.decode(blob)
    check("grey picture X=6", (d == rec).all() and np.abs(d.astype(int) - grey).max() <= 6)
    blob, rec, info = bhi2.encode(img, 8, strips=64)
    b = bytearray(blob); pos = blob.rfind(b"STRP"); b[pos + 12] ^= 0x10
    d, known, inf = bhi2.decode(bytes(b))
    bad = (np.abs(d.astype(int) - img).max(2) > 8)[known == 1].sum()
    err = np.abs(d.astype(int) - img).max(2)
    bad += (err > (inf["bound"] if inf.get("bound") is not None else 255))[known == 2].sum()
    check("damaged strip: shown from the base with its stated bound, nothing wrong shown",
          len(inf["lost_strips"]) == 1 and bad == 0, f"lost {inf['lost_strips']}, bound {inf.get('bound')}")
    b = bytearray(blob); pos = blob.find(b"BASE"); b[pos + 30] ^= 1
    try:
        bhi2.decode(bytes(b)); check("damaged base refused", False)
    except ValueError:
        check("damaged base refused", True)
    # survival dial for the base (--levels): a lost level shows the coarser ones, blurry but within the stated bound
    blob, rec, info = bhi2.encode(img, 8, levels_split=True, strips=64)
    d, known, inf = bhi2.decode(blob)
    check("--survive file decodes exactly", (d == rec).all() and (known == 1).all(), f"{len(blob):,} bytes")
    ch_, _ = bhi2.read_chunks(blob)
    for lose, name in ((lambda kd: kd[0] == "BLVL" and kd[1][0] == 5, "finest base level lost"),
                       (lambda kd: kd[0] == "BLVL" and kd[1][0] >= 2, "four base levels lost")):
        out = bytearray(blob[:8])
        for kd in ch_:
            if not lose(kd):
                out += bhi2._chunk(kd[0], kd[1])
        d, known, inf = bhi2.decode(bytes(out))
        worst = int(np.abs(d.astype(int) - img).max())
        check(f"{name}: blurry but true", inf["partial"] and worst <= inf["bound"], f"worst {worst} <= stated {inf['bound']}")
    out = bytearray(blob[:8])
    for kd in ch_:
        if not (kd[0] == "BLVL" and kd[1][0] == 0):
            out += bhi2._chunk(kd[0], kd[1])
    try:
        bhi2.decode(bytes(out)); check("coarsest base level lost: refused", False)
    except ValueError:
        check("coarsest base level lost: refused", True)
    print("3. teacher model file")
    import bh_teacher_np as T
    net = T.FloatNet(4, 3, 8, 2, seed=3)
    x = np.random.default_rng(0).normal(0, 1, (4, 32, 32, 4)).astype(np.float32)
    for _ in range(3):
        net.step(x, np.zeros((4, 32, 32, 3), np.float32) + 0.01)
    path = os.path.join(HERE, "_selftest_model.bhm")
    mid = T.save_bhm(path, net.to_int(x), 3, 1, 0, "selftest")
    tn = T.load_bhm(path)
    a = tn.apply(img, 64); b2 = tn.apply(img, 64, band=17)
    check("teacher model saves, loads, and gives the same result in any band size", tn.model_id == mid and (a == b2).all())
    os.remove(path)
    print("4. .bhv video")
    if shutil.which("ffmpeg"):
        import bhv
        frames = [tuple(np.ascontiguousarray(p) for p in
                        (np.roll(img[..., 1], s, 1)[:192, :288], np.roll(img[::2, ::2, 0], s // 2, 1)[:96, :144],
                         np.roll(img[::2, ::2, 2], s // 2, 1)[:96, :144])) for s in range(0, 12, 2)]
        for kind in (0, 1):
            blob, recs, st = bhv.encode(frames, (30, 1), 6, kind, 23, 4)
            out, known, info = bhv.decode(blob)
            ok = all((p == q).all() for f1, f2 in zip(out, recs) for p, q in zip(f1, f2))
            worst = max(int(np.abs(p.astype(int) - q).max()) for f1, f2 in zip(out, frames) for p, q in zip(f1, f2))
            check(f".bhv {'native' if kind == 0 else 'H.264 base'} X=6", ok and worst <= 6, f"{len(blob):,} bytes, worst {worst}")
        blob, recs, st = bhv.encode(frames, (30, 1), 6, 0, 23, 4, residual=100)     # force the change pictures (FRM2)
        out, known, info = bhv.decode(blob)
        ok = all((p == q).all() for f1, f2 in zip(out, recs) for p, q in zip(f1, f2))
        worst = max(int(np.abs(p.astype(int) - q).max()) for f1, f2 in zip(out, frames) for p, q in zip(f1, f2))
        check(".bhv native with change pictures (FRM2) X=6", ok and worst <= 6 and st.get("res_frames", 0) > 0,
              f"{st.get('res_frames', 0)} change pictures, worst {worst}")
    else:
        print("  (skipped: ffmpeg not installed)")
    print(f"\n{'ALL PASSED' if not fails else str(fails) + ' FAILED'}  ({time.time() - t0:.0f} s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
