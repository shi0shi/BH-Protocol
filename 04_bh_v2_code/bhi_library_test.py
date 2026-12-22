#!/usr/bin/env python3
"""bhi_library_test.py - tests Shio's §94 idea: a picture library that fills all 27,931 BH stack slots.

PREDICTIONS (written before running, Oct 21 evening):
  L1  Standalone (his literal idea: the picture = block colours + one library stack per 8x8 block, fix-up layer on top
      for the promise) needs at least 1.5x the bytes of .bhi v2 at the same promise, on photos (X = 8 and 16).
  L2  As an extra step inside .bhi v2 (wavelet base + library + fix-up), the LEARNED library saves less than 3% on photos
      at the same promise and the same average quality.
  L3  It helps more on screens (text, code) than on photos.
  L4  The learned library beats the shapes-only library in every case.
  L5  Bigger library helps, with diminishing returns: 31 -> 961 -> 27,931 entries, each step gains less than the last.
  L6  A library trained with frames from Shio's own clips helps more on his carpet/room frames than the general one
      (same lesson as the teacher: it learns the footage it saw).

HOW IT'S MEASURED
  Every result keeps the promise for real: the BH fix-up layer (the same one .bhi v2 uses) checks every pixel, and
  the picture is decoded back and checked (worst pixel <= X). Wavelet and fix-up bytes are real coded bytes. The
  library side information (stack length, stack id, size, sign per block) is the exact cost of an adaptive coder
  (sum of -log2 of the adaptive odds), which a range coder matches within a few bytes; plus 36 bytes for the library
  link (SHA-256) and a header.
  Same quality: every method makes many files (different base steps and library strengths); we keep the best ones
  (most quality for the bytes) and read off how many bytes each needs for the same PSNR as .bhi v2 (average over the
  range where both have files, "BD-rate"). Negative = the library saves bytes.
  Training pictures never include the test pictures.
Run: python bhi_library_test.py [--fast]   -> bhi_library_results.txt, bhi_library_view.png
"""
import math
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhcore as B            # noqa: E402
import bhi2                   # noqa: E402
import bh_stack_library as L  # noqa: E402

N = 8                     # block size
G0, NG = 4.0, 16          # gain steps: G0 * 2^(q/2), q = 0..15
LIB_HEADER_BYTES = 36
MODELS = os.path.join(HERE, "models")
TEST = os.path.join(HERE, "..", "testimgs")
CLIPS = os.path.join(HERE, "..", "02_prototypes_and_tests", "video_clips")

OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255 * 255 / m)


# ------------------------------------------------------------------------------------------- pictures
def test_pictures():
    out = []
    for name, fn, sub in [("cat", "cat.png", 1), ("coffee", "coffee.png", 1), ("astronaut", "astronaut.png", 1),
                          ("carpet frame", "carpet.png", 2), ("room frame", "room.png", 2)]:
        img = np.array(Image.open(os.path.join(TEST, fn)).convert("RGB"))[::sub, ::sub]
        out.append((name, np.ascontiguousarray(img), "photo"))
    for name, fn in [("screen: code", "screen_code.png"), ("screen: document", "screen_doc.png")]:
        p = os.path.join(HERE, "..", "02_prototypes_and_tests", "bhi_plane32", fn)
        out.append((name, np.array(Image.open(p).convert("RGB")), "screen"))
    return out


def _synthetic_screens(n=6, seed=7):
    """Training screens: random text, code and boxes (never the test screens)."""
    from PIL import ImageDraw, ImageFont
    rng = np.random.default_rng(seed)
    fonts = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    fonts = [f for f in fonts if os.path.exists(f)]
    words = ("the of and to in is for on that with as by data node core field library stack promise wavelet "
             "return value if else while def class import print open close socket packet bubble swarm").split()
    outs = []
    for k in range(n):
        bg = tuple(int(v) for v in (rng.integers(200, 256, 3) if k % 2 == 0 else rng.integers(10, 50, 3)))
        im = Image.new("RGB", (800, 600), bg)
        d = ImageDraw.Draw(im)
        for _ in range(int(rng.integers(3, 7))):
            x0, y0 = rng.integers(0, 700), rng.integers(0, 500)
            d.rectangle((x0, y0, x0 + rng.integers(40, 300), y0 + rng.integers(20, 120)),
                        fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
        y = 8
        while y < 590:
            f = ImageFont.truetype(fonts[int(rng.integers(len(fonts)))], int(rng.integers(11, 22)))
            col = tuple(int(v) for v in (rng.integers(0, 90, 3) if k % 2 == 0 else rng.integers(170, 256, 3)))
            line = " ".join(rng.choice(words, int(rng.integers(3, 12))))
            d.text((int(rng.integers(4, 60)), y), line, fill=col, font=f)
            y += int(rng.integers(14, 30))
        outs.append(np.array(im))
    return outs


def training_pictures(with_clips=False):
    import skimage.data as sd
    pics = []
    for n in ["brick", "grass", "gravel", "camera", "moon", "rocket", "hubble_deep_field", "retina", "page", "text",
              "colorwheel", "logo", "coins", "clock", "cell", "immunohistochemistry"]:
        try:
            a = getattr(sd, n)()
        except Exception:
            continue
        if a.dtype != np.uint8:
            continue
        if a.ndim == 3 and a.shape[2] == 4:
            a = a[..., :3]
        if a.ndim == 2:
            a = np.stack([a] * 3, -1)
        if max(a.shape[:2]) > 1100:
            a = a[::2, ::2]
        pics.append(np.ascontiguousarray(a))
    pics += _synthetic_screens()
    if with_clips:
        import subprocess
        for clip, ts in (("still_carpet.mp4", (0.5, 4.0, 6.0)), ("moving_carpet.mp4", (1.0, 3.0, 5.0))):
            for t in ts:
                r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", os.path.join(CLIPS, clip),
                                    "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
                a = np.array(Image.open(__import__("io").BytesIO(r.stdout)).convert("RGB"))[::2, ::2]
                pics.append(np.ascontiguousarray(a))
    return pics


# ------------------------------------------------------------------------------------------- pieces
def blocks_of(plane):
    """Full 8x8 blocks of a 2-D array -> (nb, 64), plus grid size."""
    h, w = plane.shape
    by, bx = h // N, w // N
    a = plane[:by * N, :bx * N].reshape(by, N, bx, N).transpose(0, 2, 1, 3).reshape(by * bx, N * N)
    return a, by, bx


def unblocks(a, by, bx, shape):
    out = np.zeros(shape, np.float64)
    out[:by * N, :bx * N] = a.reshape(by, bx, N, N).transpose(0, 2, 1, 3).reshape(by * N, bx * N)
    return out


def luma_target(img, ref):
    """What the library should add: the average over R, G, B of (original - reference). Adding the same value to all
    three channels is what a brightness-only (luma) library correction does."""
    return (img.astype(np.float64) - ref.astype(np.float64)).mean(axis=2)


def training_pieces(pics, kind, rng, per_pic=60000):
    out = []
    for img in pics:
        if kind == "texture":
            tgts = [img.astype(np.float64).mean(axis=2)]
        else:   # what the wavelet base leaves behind, at a few base steps
            tgts = [luma_target(img, bhi2.build_base(img, d)["cur"]) for d in (3.0, 6.0, 12.0)]
        for t in tgts:
            h, w = t.shape
            for _ in range(2):
                ys = rng.integers(0, h - N, per_pic // (2 * len(tgts))); xs = rng.integers(0, w - N, len(ys))
                P = np.stack([t[y:y + N, x:x + N] for y, x in zip(ys, xs)])
                P = P - P.mean(axis=(1, 2), keepdims=True)
                keep = np.sqrt((P ** 2).sum(axis=(1, 2))) > 8.0          # skip flat pieces (rms < 1)
                P = P[keep]
                if len(P) == 0:
                    continue
                k = int(rng.integers(8))                                 # one of 8 flips/turns
                P = np.rot90(P, k % 4, axes=(1, 2))
                if k >= 4:
                    P = P[:, :, ::-1]
                out.append(P.reshape(len(P), -1))
    X = np.concatenate(out).astype(np.float32)
    rng.shuffle(X)
    return X


def get_library(kind, log=say):
    """kind: shapes | texture | error | error+clips. Cached in models/*.bhl."""
    os.makedirs(MODELS, exist_ok=True)
    path = os.path.join(MODELS, f"stack_library_{kind.replace('+', '_')}.bhl")
    if os.path.exists(path):
        return L.load_bhl(path)
    t = time.time()
    if kind == "shapes":
        E = L.shapes_library(N)
    else:
        rng = np.random.default_rng(1)
        pics = training_pictures(with_clips=kind.endswith("clips"))
        X = training_pieces(pics, "texture" if kind == "texture" else "error", rng)
        log(f"  training the {kind} library on {len(pics)} pictures, {len(X):,} pieces")
        E = L.learned_library(X, log=log)
    L.save_bhl(path, E, kind, N)
    E2, k2, h = L.load_bhl(path)
    log(f"  library '{kind}': {len(E2):,} entries, file {os.path.getsize(path):,} bytes, id {h[:12]}..., built in {time.time() - t:.0f}s")
    return E2, k2, h


# ------------------------------------------------------------------------------------------- adaptive cost
class Adaptive:
    """Exact code length of an adaptive frequency model (what a range coder spends, within a few bytes)."""
    def __init__(self, n):
        self.c = np.full(n, 0.5)
        self.bits = 0.0

    def code(self, s):
        self.bits -= math.log2(self.c[s] / self.c.sum())
        self.c[s] += 1


def side_bits(depth, prims, gq, sign, D):
    """depth: (nb,), prims: list of tuples, gq/sign per block (only used where depth > 0)."""
    md = Adaptive(D + 1)
    lv = [Adaptive(31), Adaptive(31), Adaptive(31)]
    gm = [Adaptive(NG) for _ in range(D)]
    sg = Adaptive(2)
    for i in range(len(depth)):
        k = int(depth[i])
        md.code(k)
        if k:
            for j, p in enumerate(prims[i]):
                lv[j].code(p)
            gm[k - 1].code(int(gq[i]))
            sg.code(int(sign[i] > 0))
    return md.bits + sum(m.bits for m in lv) + sum(m.bits for m in gm) + sg.bits


# ------------------------------------------------------------------------------------------- the library step
def library_step(target, E, depth_max, lam):
    """target: 2-D array of what to add. Returns (delta picture, side bytes, stats). Each full 8x8 block picks
    stack length 0..depth_max (0 = no library) by bytes vs error (lam = squared error worth one bit)."""
    R, by, bx = blocks_of(target)
    # (the library entries have zero average, so the block's average stays with the base / block colour)
    nb = len(R)
    ids = L.stack_ids()
    idx, cor = L.best_entries(R, E, depth_max)
    g = np.abs(cor).astype(np.float64)
    q0 = np.clip(np.round(2 * np.log2(np.maximum(g, 1e-9) / G0)), 0, NG - 1)
    best_q = q0.copy(); best_gain = np.zeros_like(g)
    for dq in (-1, 0, 1):
        q = np.clip(q0 + dq, 0, NG - 1)
        gq = G0 * 2 ** (q / 2)
        red = 2 * gq * g - gq * gq
        better = red > best_gain
        best_gain = np.where(better, red, best_gain); best_q = np.where(better, q, best_q)
    # bit estimates for the decision (refined in a second pass from the first pass's choices)
    dbits = np.full(depth_max + 1, 2.0)
    lvl_bits = [math.log2(31), math.log2(30), math.log2(29)]
    for _pass in range(2):
        costs = [lam * dbits[0] + 0 * g[:, 0]]
        for k in range(1, depth_max + 1):
            b = dbits[k] + sum(lvl_bits[:k]) + 3.0 + 1.0
            costs.append(-3 * best_gain[:, k - 1] + lam * b)
        choice = np.argmin(np.stack(costs, 1), 1)
        freq = np.bincount(choice, minlength=depth_max + 1) + 0.5
        dbits = -np.log2(freq / freq.sum())
    delta_blocks = np.zeros_like(R, dtype=np.float64)
    prims, gqs, signs = [], np.zeros(nb), np.zeros(nb)
    for i in range(nb):
        k = choice[i]
        if k == 0:
            prims.append(()); continue
        e = idx[i, k - 1]
        s = 1.0 if cor[i, k - 1] >= 0 else -1.0
        gq = G0 * 2 ** (best_q[i, k - 1] / 2)
        delta_blocks[i] = s * gq * E[e]
        prims.append(ids[e]); gqs[i] = best_q[i, k - 1]; signs[i] = s
    bits = side_bits(choice, prims, gqs, signs, depth_max)
    delta = unblocks(delta_blocks, by, bx, target.shape)
    use = np.bincount(choice, minlength=depth_max + 1) / nb
    return delta, int(math.ceil(bits / 8)) + LIB_HEADER_BYTES, use


def apply_delta(base, delta):
    return np.clip(np.round(base.astype(np.float64) + delta[..., None]), 0, 255).astype(np.uint8)


def fix_and_check(img, X, start):
    n, fl, st, rec = bhi2._fix_layer(img, X, start, True, 0)
    back, known = B.pixel_decode(st, img.shape, X, fl, base=start)
    assert (back == rec).all() and int(np.abs(rec.astype(int) - img).max()) <= X, "promise check failed"
    return n, rec


# ------------------------------------------------------------------------------------------- methods
def run_baseline(img, X, mults):
    pts = []
    for m in mults:
        d = max(1.0, m * X)
        p = bhi2.build_base(img, d)
        n, rec = fix_and_check(img, X, p["cur"])
        pts.append((len(p["data"]) + n, psnr(img, rec), dict(d=d)))
    return pts


def run_enhanced(img, X, mults, E, depth_max, lam_mults):
    pts = []
    for m in mults:
        d = max(1.0, m * X)
        p = bhi2.build_base(img, d)
        tgt = luma_target(img, p["cur"])
        for lm in lam_mults:
            delta, side, use = library_step(tgt, E, depth_max, lm * d * d)
            start = apply_delta(p["cur"], delta)
            n, rec = fix_and_check(img, X, start)
            pts.append((len(p["data"]) + side + n, psnr(img, rec), dict(d=d, lam=lm, side=side, use=use)))
    return pts


def block_means(img):
    h, w = img.shape[:2]
    by, bx = -(-h // N), -(-w // N)
    pad = np.pad(img.astype(np.float64), ((0, by * N - h), (0, bx * N - w), (0, 0)), mode="edge")
    m = pad.reshape(by, N, bx, N, 3).mean(axis=(1, 3))
    m = np.round(m).astype(np.int32)
    flat = np.repeat(np.repeat(m, N, 0), N, 1)[:h, :w]
    return m, flat


def means_bytes(m):
    """Real coded bytes for the block colours: guess each from its neighbours (MED), code the misses."""
    tot = 0
    for c in range(3):
        a = m[..., c]
        pred = np.zeros_like(a)
        for y in range(a.shape[0]):
            for x in range(a.shape[1]):
                if y == 0 and x == 0:
                    pred[y, x] = 128
                elif y == 0:
                    pred[y, x] = a[y, x - 1]
                elif x == 0:
                    pred[y, x] = a[y - 1, x]
                else:
                    L_, U, UL = a[y, x - 1], a[y - 1, x], a[y - 1, x - 1]
                    pred[y, x] = min(L_, U) if UL >= max(L_, U) else (max(L_, U) if UL <= min(L_, U) else L_ + U - UL)
        tot += len(B.ints_encode((a - pred).ravel(), a.shape[1]))
    return tot


def run_standalone(img, X, E, lam_list, depth_max=3):
    m, flat = block_means(img)
    mb = means_bytes(m)
    tgt = luma_target(img, flat)
    pts = []
    for lam in lam_list:
        delta, side, use = library_step(tgt, E, depth_max, lam)
        start = apply_delta(flat.astype(np.uint8), delta)
        q_only = psnr(img, start)
        n, rec = fix_and_check(img, X, start) if X is not None else (0, start)
        pts.append((mb + side + n, psnr(img, rec), dict(lam=lam, side=side, means=mb, fixes=n, use=use,
                                                         bytes_no_fix=mb + side, psnr_no_fix=q_only)))
    return pts


# ------------------------------------------------------------------------------------------- comparing curves
def front(pts):
    """Best files: sorted by bytes, keep those with more PSNR than every smaller file."""
    out = []
    for b, q, *_ in sorted(pts, key=lambda p: (p[0], -p[1])):
        if not out or q > out[-1][1]:
            out.append((b, q))
    return out


def bd_rate(ref, new):
    """Average % bytes difference at the same PSNR over the shared PSNR range (piecewise-linear in log bytes)."""
    fr, fn = front(ref), front(new)
    if len(fr) < 2 or len(fn) < 2:
        return None
    lo = max(fr[0][1], fn[0][1]); hi = min(fr[-1][1], fn[-1][1])
    if hi - lo < 0.05:
        return None
    qs = np.linspace(lo, hi, 50)
    lr = np.interp(qs, [p[1] for p in fr], [math.log(p[0]) for p in fr])
    ln = np.interp(qs, [p[1] for p in fn], [math.log(p[0]) for p in fn])
    return 100 * (math.exp(np.mean(ln - lr)) - 1)


def at_default(base_pts, new_pts):
    """% bytes for the same PSNR as the .bhi v2 default (base step 0.75 X)."""
    ref = [p for p in base_pts if p[2].get("default")]
    if not ref:
        return None
    b0, q0 = ref[0][0], ref[0][1]
    fn = front(new_pts)
    if q0 < fn[0][1] or q0 > fn[-1][1]:
        return None
    lb = np.interp(q0, [p[1] for p in fn], [math.log(p[0]) for p in fn])
    return 100 * (math.exp(lb) / b0 - 1)


# ------------------------------------------------------------------------------------------- main
def main(argv):
    fast = "--fast" in argv
    say(__doc__.split("Run:")[0].strip())
    say("")
    t0 = time.time()
    libs = {k: get_library(k) for k in ("shapes", "texture", "error", "error+clips")}
    pics = test_pictures()
    if fast:
        pics = pics[:1] + pics[5:6]
    mults = (0.5, 0.62, 0.75, 0.9, 1.1, 1.4, 1.8)
    lam_mults = (0.03, 0.08, 0.2, 0.5)
    Xs = (8, 16)
    summary = []
    view = {}
    for name, img, kind in pics:
        say(f"\n=== {name} ({img.shape[1]}x{img.shape[0]}, {kind}) ===")
        for X in Xs:
            base = run_baseline(img, X, mults)
            for p in base:
                p[2]["default"] = abs(p[2]["d"] - max(1.0, 0.75 * X)) < 1e-9
            dflt = [p for p in base if p[2]["default"]][0]
            say(f" Promise X={X}: .bhi v2 default {dflt[0]:,} bytes, PSNR {dflt[1]:.2f}")
            row = dict(pic=name, kind=kind, X=X, base_bytes=dflt[0], base_psnr=dflt[1])
            # library inside .bhi v2 (teacher slot)
            for lk in ("shapes", "error", "error+clips"):
                if lk == "error+clips" and name not in ("carpet frame", "room frame"):
                    continue
                E = libs[lk][0]
                pts = run_enhanced(img, X, mults, E, 3, lam_mults)
                bd = bd_rate(base, pts); ad = at_default(base, pts)
                used = np.mean([1 - p[2]["use"][0] for p in pts])
                say(f"   + library '{lk}' (27,931): same quality = {fmt(bd)} bytes (BD-rate), at the default's quality "
                    f"{fmt(ad)}; blocks using a stack: {100 * used:.1f}% on average")
                row[f"enh_{lk}"] = bd
                row[f"enh_{lk}_at"] = ad
                if lk == "error" and X == 8:
                    view[name] = (img, pts, base)
            # library size (learned error library), X = 8 only
            if X == 8:
                for D in (1, 2):
                    pts = run_enhanced(img, X, mults, libs["error"][0], D, lam_mults)
                    bd = bd_rate(base, pts)
                    say(f"   + learned library, stacks up to {D} primitive{'s' if D > 1 else ''} "
                        f"({(31, 961)[D - 1]:,} entries): {fmt(bd)} bytes (BD-rate)")
                    row[f"enh_depth{D}"] = bd
            # controls: the same promise with no library at all
            sb, srec, _ = bhi2.encode(img, X, smallest=True)
            pb, prec, _ = bhi2.encode(img, X, base="none")
            m_, flat_ = block_means(img); n_, rec_ = fix_and_check(img, X, flat_.astype(np.uint8))
            col_only = means_bytes(m_) + n_
            say(f"   controls: .bhi v2 --smallest {len(sb):,} ({psnr(img, srec):.2f} dB); BH pixel coder alone {len(pb):,} "
                f"({psnr(img, prec):.2f} dB); block colours + fix-ups, NO library {col_only:,} ({psnr(img, rec_):.2f} dB)")
            row.update(smallest=len(sb), pixel_alone=len(pb), colours_only=col_only)
            # standalone: the picture IS block colours + stacks (+ fix-up for the promise)
            for lk in ("shapes", "texture"):
                E = libs[lk][0]
                lam_list = [m * X * X for m in (0.05, 0.2, 0.8)]
                pts = run_standalone(img, X, E, lam_list)
                b = min(pts, key=lambda p: p[0])
                say(f"   standalone '{lk}': smallest {b[0]:,} bytes = {b[0] / dflt[0]:.2f}x .bhi v2 "
                    f"(colours {b[2]['means']:,} + stacks {b[2]['side']:,} + fix-ups {b[2]['fixes']:,}); PSNR {b[1]:.2f}; "
                    f"before fix-ups: {b[2]['psnr_no_fix']:.2f} dB at {b[2]['bytes_no_fix']:,} bytes")
                row[f"sa_{lk}"] = b[0] / dflt[0]
                row[f"sa_{lk}_vs_colours"] = b[0] / col_only
                row[f"sa_{lk}_vs_smallest"] = b[0] / len(sb)
                row[f"sa_{lk}_nofix"] = (b[2]['bytes_no_fix'], b[2]['psnr_no_fix'])
            summary.append(row)
    # ---------------------------------------------------------------- summary
    say("\n\nSUMMARY (bytes for the same promise AND the same average quality as .bhi v2; negative = library saves)")
    say(f"{'picture':18s} {'X':>3s} {'shapes':>8s} {'learned':>8s} {'+clips':>8s} {'31 only':>8s} {'961':>8s} "
        f"{'standalone shapes':>18s} {'standalone learned':>19s} {'learned vs no-library':>22s}")
    for r in summary:
        say(f"{r['pic']:18s} {r['X']:3d} {fmt(r.get('enh_shapes')):>8s} {fmt(r.get('enh_error')):>8s} "
            f"{fmt(r.get('enh_error+clips')):>8s} {fmt(r.get('enh_depth1')):>8s} {fmt(r.get('enh_depth2')):>8s} "
            f"{r['sa_shapes']:17.2f}x {r['sa_texture']:18.2f}x {r['sa_texture_vs_colours']:21.2f}x")
    photos = [r for r in summary if r["kind"] == "photo"]
    screens = [r for r in summary if r["kind"] == "screen"]

    def avg(rows, k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return (sum(v) / len(v)) if v else None
    say("")
    for lab, rows in (("photos", photos), ("screens", screens)):
        say(f"average, {lab}: shapes {fmt(avg(rows, 'enh_shapes'))}, learned {fmt(avg(rows, 'enh_error'))}, "
            f"standalone shapes {avg(rows, 'sa_shapes'):.2f}x, standalone learned {avg(rows, 'sa_texture'):.2f}x")
    # ---------------------------------------------------------------- verdicts
    say("\nVERDICTS")
    sa_ph = [r["sa_texture"] for r in photos] + [r["sa_shapes"] for r in photos]
    say(f"  L1 standalone >= 1.5x .bhi v2 on photos: {'PASS' if min(sa_ph) >= 1.5 else 'FAIL'} "
        f"(range {min(sa_ph):.2f}x - {max(sa_ph):.2f}x of the default file, which also has 3-6 dB more average quality; "
        f"vs .bhi v2 --smallest: {min(r['sa_texture_vs_smallest'] for r in photos):.2f}x - "
        f"{max(r['sa_shapes_vs_smallest'] for r in photos):.2f}x)")
    vc = [r["sa_texture_vs_colours"] for r in summary]
    say(f"  (extra) does the library itself help the standalone picture? learned stacks vs the same picture with NO "
        f"library: {min(vc):.2f}x - {max(vc):.2f}x (below 1 = the library helps)")
    lp = [r["enh_error"] for r in photos if r.get("enh_error") is not None]
    say(f"  L2 learned library saves < 3% on photos: {'PASS' if all(v > -3 for v in lp) else 'FAIL'} "
        f"(range {min(lp):+.2f}% to {max(lp):+.2f}%)")
    ls = [r["enh_error"] for r in screens if r.get("enh_error") is not None]
    say(f"  L3 helps more on screens than photos: {'PASS' if np.mean(ls) < np.mean(lp) else 'FAIL'} "
        f"(screens {np.mean(ls):+.2f}%, photos {np.mean(lp):+.2f}%)")
    l4 = [(r.get("enh_error"), r.get("enh_shapes")) for r in summary]
    l4ok = all(a is not None and b is not None and a <= b for a, b in l4)
    say(f"  L4 learned beats shapes everywhere: {'PASS' if l4ok else 'FAIL'} "
        f"({sum(1 for a, b in l4 if a is not None and b is not None and a <= b)} of {len(l4)})")
    d1 = avg([r for r in summary if r['X'] == 8], 'enh_depth1'); d2 = avg([r for r in summary if r['X'] == 8], 'enh_depth2')
    d3 = avg([r for r in summary if r['X'] == 8], 'enh_error')
    ok5 = d1 is not None and d2 is not None and d3 is not None and d3 <= d2 <= d1 and (d1 - d2) >= (d2 - d3)
    say(f"  L5 bigger library helps, diminishing: {'PASS' if ok5 else 'FAIL'} "
        f"(31: {fmt(d1)}, 961: {fmt(d2)}, 27,931: {fmt(d3)}; X=8 average)")
    c6 = [(r.get("enh_error+clips"), r.get("enh_error")) for r in summary if r.get("enh_error+clips") is not None]
    ok6 = bool(c6) and all(a < b for a, b in c6)
    say(f"  L6 your-clips library helps more on your frames: {'PASS' if ok6 else ('FAIL' if c6 else 'not run')} "
        + ", ".join(f"{fmt(a)} vs {fmt(b)}" for a, b in c6))
    say(f"\n(total time {time.time() - t0:.0f}s)")
    open(os.path.join(HERE, "bhi_library_results.txt"), "w").write("\n".join(OUT) + "\n")
    try:
        draw_view(view, libs)
    except Exception as e:      # the picture is a bonus
        print("view failed:", e)


def fmt(v):
    return "-" if v is None else f"{v:+.1f}%"


def draw_view(view, libs):
    """Library samples (shapes vs learned) and, for one picture, where the blocks used a stack."""
    path = os.path.join(HERE, "bhi_library_view.png")
    L.draw_library_preview(os.path.join(HERE, "stack_library_samples.png"), libs["shapes"][0], libs["error"][0])


if __name__ == "__main__":
    main(sys.argv[1:])
