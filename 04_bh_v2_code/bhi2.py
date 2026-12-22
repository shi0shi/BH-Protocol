#!/usr/bin/env python3
"""bhi2.py - BH Image (.bhi) version 2: every BH picture idea in one file (Oct 21, 2026).

THE PIPELINE (each step is optional except the last; the receiver runs the same steps and gets the same pixels)
  1. BASE      block-free wavelet picture (no 8x8 grid, so nothing to "deblock"); colour as YCoCg
  2. TEACHER   learned clean-up filter (bh_teacher_np.py, trained on the RTX 3090), exact integer maths
  3. GRAIN     Shio grain: blended, strength-matched, none in shadows, none on shapes ("looks real")
  4. FIX-UP    BH promise layer: every pixel that is more than X off gets fixed, so the whole picture keeps
               "never off by more than X" no matter what steps 1-3 did. Colour bond (red/blue lean on green),
               8x8 skip flags (dark matter: "still within X"), strips that each carry their own check.
  With no base, step 4 alone is the exact / small-X pixel coder (guess from neighbours, send the miss).

USE
  python bhi2.py encode photo.png photo.bhi                 exact (bit-for-bit)
  python bhi2.py encode photo.png photo.bhi --x 8           promise: every pixel within 8/255 (best picture for its size)
  python bhi2.py encode photo.png photo.bhi --x 8 --smallest   same promise, fewest bytes (more fixed pixels, lower average)
  python bhi2.py encode photo.png photo.bhi --x 8 --grain   ... and Shio grain ("looks real", still within 8)
  python bhi2.py encode photo.png photo.bhi --x 8 --grain 2 ... more texture (costs more fix-ups, still within 8)
  python bhi2.py encode photo.png photo.bhi --x 8 --teacher models/my_teacher.bhm
  python bhi2.py encode photo.png photo.bhi --quality 16    base only, no fix-ups; the file states the real worst pixel
  python bhi2.py encode photo.png photo.bhi --strips 64     survival dial: 64-row strips, each decodable alone
  python bhi2.py encode photo.png photo.bhi --x 8 --levels  survival dial for the base: one chunk per wavelet level
  python bhi2.py encode photo.png photo.bhi --x 8 --survive  both (--strips 64 --levels)
  python bhi2.py encode screen.png screen.bhi               screens (text, code, apps) are found by themselves (Oct 22):
                                                            block-colour base + match memory, used only when it pays
  python bhi2.py decode photo.bhi back.png                  (unknown strips come out grey + listed)
  python bhi2.py info photo.bhi
Options: --base none|wavelet|blocks|auto  --no-bond  --no-screen (skip the screen tools)  --models DIR (teacher models)

SCREEN MODE (Oct 22): for pictures where most pixels repeat their left neighbour (screenshots, text, code, apps):
  BLOCKS base: the most common colour of each 16x16 (or 8x8) block, so the background is exact and only the text needs
         fixing; and MATCH MEMORY in the fix-up layer: if a pixel's neighbourhood was seen before, guess what came next
         there (repeated letters and icons). Both are tried and kept only if they pay (rule B3).

FILE LAYOUT (big-endian). Signature 89 42 48 49 0D 0A 1A 0A, then chunks [len u32][type][data][CRC-32]:
  HEAD  w u32, h u32, channels u8, version u8 (2, or 3 when a screen tool is used), X u8 (255 = no fix layer),
        flags u16, strip_rows u16, base u8 (0 none, 1 wavelet, 2 blocks), extras u8 (bit 0 teacher, bit 1 grain)
        (version 3 = blocks base or match memory: older readers refuse it instead of misreading it)
  PROM  the promise in words, e.g. "every pixel within 8/255 of the original"
  LOOK  only with grain: "texture synthesized (Shio grain) - not measured detail"
  BASE  levels u8, rho i8, quality value u8, nsteps u8, steps u16 x nsteps, then the coded wavelet
  BLKS  (blocks base) block size u8, colour rule u8 (0 = most common colour), rows u16, cols u16, then per channel:
        nbytes u32 + the block colours (each guessed from its neighbours with MED, misses coded)
  BASP  (instead of BASE, with --levels) same header + groups u8 + for k = 1..groups-1 the worst pixel (u8) if only
        the first k level chunks arrive + tile size u8. The coded wavelet is in BLVL chunks.
  BLVL  group u8 (0 = coarsest, LL) + that level's coded data. A lost level: the levels before it are shown
        "blurry but true, within Y" (no fix-ups); a lost LL: refused.
  BBND  optional bound maps (worst pixel per 32x32 tile): for "finest level lost", "two finest lost" and
        "base only, fix-up strip lost". Lets a lost strip show the base with its measured bound instead of grey.
  TCHR  teacher link: model SHA-256 (32 bytes) + name. The decoder refuses if it doesn't have that exact model.
  GRAN  strength u8, seed u32, rows u16, cols u16, coded level map
  STRP  strip index u16 + coded fix-up/pixel data (one chunk per strip)
  META  notes (key=value lines)
  END
A damaged STRP chunk shows the base there with its measured bound (BBND), or grey if there is no bound. A damaged BLVL
chunk shows the coarser levels with their bound. Anything else damaged: the file is refused (never wrong).
known mask from decode(): 1 = within the promise X, 2 = within a looser stated bound (info["bound"] / ["bound_tiles"]),
0 = unknown (grey).
Version 1 files (.bhi v1) still open (bhi_v1_core.c).
"""
import hashlib
import os
import struct
import sys
import zlib

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhcore as B          # noqa: E402
import bh_grain as G        # noqa: E402

SIG = b"\x89BHI\r\n\x1a\n"
NORM = {1: (1.0113, 1.0113, 0.7871), 2: (1.3199, 1.3199, 0.9671), 3: (1.8279, 1.8279, 1.3743),
        4: (2.465, 2.4652, 1.8791), 5: (3.2781, 3.2783, 2.5094), 6: (4.3409, 4.3413, 3.3265)}
LLNORM = {5: 4.2831, 6: 5.6655}
CHROMA = 2.0
LEVELS = 5
THETA, RHO = 97, 0
MODEL_DIRS = [os.path.join(HERE, "models"), os.path.join(os.path.expanduser("~"), ".bh", "models")]


def wavelet_steps(d, levels=LEVELS, chroma=CHROMA):
    """Quantizer step per band, so a step of d brightness levels costs the same picture error in every band."""
    out = []
    for cc in (0, 1):
        dd = d * (chroma if cc else 1.0)
        out.append(max(1, round(4 * dd / LLNORM[levels])))
        for L in range(1, levels + 1):
            for o in range(3):
                out.append(max(1, round(4 * dd / NORM[L][o])))
    return np.array(out, np.int32)


def quality_value(d):
    return int(min(255, round(8 * d)))


# ----------------------------------------------------------------------------------- screen mode (Oct 22)
def screen_score(img):
    """Share of pixels identical to their left neighbour: screens 0.8-0.9, camera photos under 0.1."""
    a = img if img.ndim == 3 else img[..., None]
    return float(np.mean(np.all(a[:, 1:] == a[:, :-1], axis=2))) if a.shape[1] > 1 else 0.0


def looks_like_screen(img):
    return screen_score(img) >= 0.3


def _med_pred(a):
    """MED guess for every cell of a 2-D int grid from its left, upper and upper-left cells (raster order)."""
    p = np.zeros_like(a)
    if a.size == 0:
        return p
    p[0, 0] = 128; p[0, 1:] = a[0, :-1]; p[1:, 0] = a[:-1, 0]
    L, U, UL = a[1:, :-1], a[:-1, 1:], a[:-1, :-1]
    mx, mn = np.maximum(L, U), np.minimum(L, U)
    p[1:, 1:] = np.where(UL >= mx, mn, np.where(UL <= mn, mx, L + U - UL))
    return p


def block_colours(img, N):
    """Most common colour of every N x N block. Returns (grid (by, bx, ch) int32, flat picture uint8)."""
    a = img if img.ndim == 3 else img[..., None]
    h, w, ch = a.shape
    by, bx = -(-h // N), -(-w // N)
    pad = np.pad(a, ((0, by * N - h), (0, bx * N - w), (0, 0)), mode="edge").astype(np.int64)
    key = np.zeros(pad.shape[:2], np.int64)
    for c in range(ch):
        key = (key << 8) | pad[..., c]
    blk = key.reshape(by, N, bx, N).transpose(0, 2, 1, 3).reshape(by * bx, N * N)
    srt = np.sort(blk, axis=1)
    # most common value per row of a sorted array: longest run (ties: the smallest colour)
    change = np.ones_like(srt, bool); change[:, 1:] = srt[:, 1:] != srt[:, :-1]
    idx = np.arange(N * N)[None, :].repeat(srt.shape[0], 0)
    start = np.maximum.accumulate(np.where(change, idx, 0), axis=1)
    runlen = idx - start + 1
    best = np.argmax(runlen, axis=1)                     # end of the longest run
    mode = srt[np.arange(srt.shape[0]), best].reshape(by, bx)
    grid = np.stack([(mode >> (8 * (ch - 1 - c))) & 255 for c in range(ch)], 2).astype(np.int32)
    flat = np.repeat(np.repeat(grid, N, 0), N, 1)[:h, :w].astype(np.uint8)
    return grid, (flat if img.ndim == 3 else flat[..., 0]).copy()


def blocks_payload(grid, N):
    by, bx, ch = grid.shape
    out = struct.pack(">BBHH", N, 0, by, bx)
    for c in range(ch):
        coded = B.ints_encode((grid[..., c] - _med_pred(grid[..., c])).ravel(), bx)
        out += struct.pack(">I", len(coded)) + coded
    return out


def blocks_decode(data, shape):
    N, rule, by, bx = struct.unpack(">BBHH", data[:6])
    if rule != 0:
        raise ValueError(f"unknown block colour rule {rule}")
    h, w = shape[:2]; ch = 1 if len(shape) == 2 else shape[2]
    grid = np.zeros((by, bx, ch), np.int32); p = 6
    for c in range(ch):
        n, = struct.unpack(">I", data[p:p + 4]); r = B.ints_decode(data[p + 4:p + 4 + n], by * bx, bx).reshape(by, bx)
        p += 4 + n
        g = grid[..., c]
        for y in range(by):                              # undo the MED guess, cell by cell (raster order)
            for x in range(bx):
                if y == 0 and x == 0:
                    pr = 128
                elif y == 0:
                    pr = g[y, x - 1]
                elif x == 0:
                    pr = g[y - 1, x]
                else:
                    L, U, UL = g[y, x - 1], g[y - 1, x], g[y - 1, x - 1]
                    pr = min(L, U) if UL >= max(L, U) else (max(L, U) if UL <= min(L, U) else L + U - UL)
                g[y, x] = pr + r[y, x]
    flat = np.repeat(np.repeat(np.clip(grid, 0, 255), N, 0), N, 1)[:h, :w].astype(np.uint8)
    return flat if ch == 3 else flat[..., 0].copy()


# ----------------------------------------------------------------------------------- chunks
def _chunk(kind, data):
    t = kind.encode("ascii")
    return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)


def read_chunks(blob):
    """Returns (list of (type, data, ok), complete). Stops at the first chunk whose length can't be trusted."""
    if blob[:8] != SIG:
        raise ValueError("not a .bhi file (signature wrong)")
    pos, out, complete = 8, [], False
    while pos + 12 <= len(blob):
        n, = struct.unpack(">I", blob[pos:pos + 4])
        kind = blob[pos + 4:pos + 8].decode("ascii", "replace")
        if pos + 12 + n > len(blob):
            break
        data = blob[pos + 8:pos + 8 + n]
        crc, = struct.unpack(">I", blob[pos + 8 + n:pos + 12 + n])
        ok = zlib.crc32(blob[pos + 4:pos + 8 + n]) & 0xFFFFFFFF == crc
        out.append((kind, data, ok)); pos += 12 + n
        if kind == "END " and ok:
            complete = True
            break
    return out, complete


# ----------------------------------------------------------------------------------- teacher library
def find_model(model_id, dirs=None):
    import bh_teacher_np as T
    for d in (dirs or []) + MODEL_DIRS:
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith(".bhm"):
                p = os.path.join(d, f)
                if hashlib.sha256(open(p, "rb").read()).hexdigest() == model_id:
                    return T.load_bhm(p)
    return None


# ----------------------------------------------------------------------------------- encode
def _fix_layer(img, X, base, bond, strips, flags_extra=0, screen=False):
    """Try with and without guessing the base's error from the neighbours; keep the smaller.
    screen=True also tries the match memory (Oct 22); every option is kept only if it makes the file smaller."""
    best = None
    tries = [0] if base is None else [B.F_BLOCKSKIP, B.F_BLOCKSKIP | B.F_SPATIAL]
    bonds = [B.F_BOND, 0] if (bond and img.ndim == 3) else [0]      # rule B3: bond only if it pays (measured)
    if screen and img.ndim == 3 and bond:
        bonds = [B.F_BOND]                                         # colour screens: the bond always won (Oct 22 tests)
    first = [t | bb for t in tries for bb in bonds]
    if screen:      # stage 1: base options with the plain match memory; stage 2: the other match options on the winner
        first = [f | B.F_MATCH for f in first]
    for f in first:
        fl = f | flags_extra
        st, rec = B.pixel_encode(img, X, fl, base=base, strip_rows=strips)
        n = sum(map(len, st))
        if best is None or n < best[0]:
            best = (n, fl, st, rec)
    if screen:
        core = best[1] & ~(B.F_MATCH | B.F_MATCH0 | B.F_MATCHPX)
        more = [0, B.F_MATCH | B.F_MATCHPX]
        if X == 0:
            more += [B.F_MATCH | B.F_MATCH0, B.F_MATCH | B.F_MATCH0 | B.F_MATCHPX]
        for m in more:
            fl = core | m
            st, rec = B.pixel_encode(img, X, fl, base=base, strip_rows=strips)
            n = sum(map(len, st))
            if n < best[0]:
                best = (n, fl, st, rec)
    return best


def build_base(img, d, teacher=None, grain=False, seed=1, promise=None):
    """Steps 1-3. Returns dict with the parts and the picture the fix-up layer starts from."""
    steps = wavelet_steps(d)
    data, rec = B.wavelet_encode(img, steps, LEVELS, THETA, RHO)
    cur = rec
    if teacher is not None:
        cur = teacher.apply(cur, quality_value(d))
    gl, gs = None, 0
    if grain:
        gl, gs = G.choose(img, cur, seed, X=promise, slack=0 if grain == 1 else 4)
        if gs:
            cur = G.apply(cur, gl, gs, seed)
    return dict(d=d, steps=steps, data=data, rec=rec, cur=cur, glevels=gl, gstrength=gs, seed=seed)


def encode(img, X=0, base="auto", quality=None, teacher=None, grain=False, strips=0, bond=True, meta=None,
           verbose=False, teacher_check=True, smallest=False, levels_split=False, screen=True):
    """See _encode. With a teacher, the picture is also made without it, and the teacher is used only if it pays
    (smaller file, or at most 2% bigger with at least +0.1 dB): a library link is used only when it earns its keep."""
    out = _encode(img, X, base, quality, teacher, grain, strips, bond, meta, verbose, smallest, levels_split, screen)
    if teacher is None or not teacher_check:
        return out
    alt = _encode(img, X, base, quality, None, grain, strips, bond, meta, verbose, smallest, levels_split, screen)
    def q(r):
        m = np.mean((r.astype(np.float64) - img) ** 2)
        return 99.0 if m == 0 else 10 * np.log10(255 * 255 / m)
    (bt, rt, it), (b0, r0, i0) = out, alt
    use = len(bt) < len(b0) or (len(bt) <= 1.02 * len(b0) and q(rt) >= q(r0) + 0.1)
    (it if use else i0)["teacher_used"] = use
    return out if use else alt


TILE = 32


def tile_max(err, T=TILE):
    """worst value per T x T tile (err: 2-D)."""
    h, w = err.shape
    ty, tx = -(-h // T), -(-w // T)
    e = np.pad(err, ((0, ty * T - h), (0, tx * T - w)))
    return np.minimum(e.reshape(ty, T, tx, T).max(axis=(1, 3)), 255).astype(np.int32)


def _worst(a, b):
    d = np.abs(a.astype(np.int16) - b)
    return d.max(axis=2) if d.ndim == 3 else d


def _bound_map_chunk(maps):
    """maps: list of (k, 2-D int array). k = number of level chunks received; 255 = full base, no fix-ups."""
    out = b""
    for k, m in maps:
        coded = B.ints_encode(m.ravel(), m.shape[1])
        out += struct.pack(">BHHI", k, m.shape[0], m.shape[1], len(coded)) + coded
    return out


def _read_bound_maps(data):
    maps, p = {}, 0
    while p + 9 <= len(data):
        k, r, c, n = struct.unpack(">BHHI", data[p:p + 9])
        maps[k] = B.ints_decode(data[p + 9:p + 9 + n], r * c, c).reshape(r, c)
        p += 9 + n
    return maps


def _encode(img, X=0, base="auto", quality=None, teacher=None, grain=False, strips=0, bond=True, meta=None,
            verbose=False, smallest=False, levels_split=False, screen_ok=True):
    """img: uint8 (h, w) or (h, w, 3). X: promise (0 = exact, None = no fix layer: the file states the measured
    worst pixel). Returns (file bytes, picture the receiver will see, info)."""
    img = np.ascontiguousarray(img, np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = np.ascontiguousarray(img[..., :3])
    h, w = img.shape[:2]; ch = 1 if img.ndim == 2 else 3
    if strips and strips % 8:
        strips = (strips // 8 + 1) * 8
    screen = bool(screen_ok) and X is not None and quality is None and teacher is None and not grain and looks_like_screen(img)
    if base == "auto":
        base = "none" if (X is not None and X <= 2 and quality is None) else "wavelet"
    if base == "blocks":
        screen = True
    if (teacher is not None or grain) and base == "none":
        base = "wavelet"
    if X is None and base == "none":
        raise ValueError("no promise and no base: nothing to send")
    parts = None
    if base == "none":
        n, fl, st, rec = _fix_layer(img, X, None, bond, strips, screen=screen)
    elif base == "blocks":
        if X is None:
            raise ValueError("the blocks base needs a promise (--x)")
        fl, st, rec = 0, [], None                       # filled in by the screen-mode step below
    elif quality is not None:
        parts = build_base(img, quality, teacher, grain, promise=X)
        if X is None:
            st, fl, rec = [], 0, parts["cur"]
        else:
            n, fl, st, rec = _fix_layer(img, X, parts["cur"], bond, strips)
    else:
        if X is None:
            raise ValueError("give --x or --quality")
        # Default ("best picture"): base step 0.75 X. Tested Oct 21: at the same size this beats AVIF 4:4:4 on most
        # pictures and almost no pixel needs a fix (no dots). --smallest: search the step that gives the fewest bytes
        # (more fixes, lower average quality, same promise).
        cands = []
        steps_try = [max(1.0, X * f) for f in (0.75, 1.0, 1.4, 2.0, 2.8)] if smallest else \
            ([max(1.0, 0.75 * X), max(1.0, 1.4 * X)] if X <= 4 else [max(1.0, 0.75 * X)])
        for d in steps_try:
            p = build_base(img, d, teacher, grain, promise=X)
            n, fl_, st_, rec_ = _fix_layer(img, X, p["cur"], bond, strips)
            tot = len(p["data"]) + n
            cands.append((tot, d, p, fl_, st_, rec_))
            if verbose:
                print(f"  base step {d:5.1f}: base {len(p['data']):,} + fixes {n:,} = {tot:,} bytes")
        def worth(c_bytes, c_rec):
            # picture-for-its-size score: bytes, discounted 20% per dB of PSNR (about what +1 dB costs AVIF/JPEG)
            m = np.mean((c_rec.astype(np.float64) - img) ** 2)
            return c_bytes / 1.2 ** (10 * np.log10(255 * 255 / max(m, 1e-9)))
        if smallest:
            best = min(c[0] for c in cands)
            tot, d, parts, fl, st, rec = min([c for c in cands if c[0] <= best * 1.03], key=lambda c: c[1])
        else:
            tot, d, parts, fl, st, rec = min(cands, key=lambda c: worth(c[0], c[5]))
        if X <= 4 or smallest:
            # pixel coder alone may win at small X, and (tested Oct 21 evening) on screens/text at any X in --smallest
            n0, fl0, st0, rec0 = _fix_layer(img, X, None, bond, strips, screen=screen)
            if (n0 < tot) if smallest else (worth(n0, rec0) < worth(tot, rec)):
                parts, fl, st, rec, base = None, fl0, st0, rec0, "none"
            tot = len(parts["data"]) + sum(map(len, st)) if parts is not None else sum(map(len, st))
        elif screen:
            n0, fl0, st0, rec0 = _fix_layer(img, X, None, bond, strips, screen=True)
            if worth(n0, rec0) < worth(tot, rec):
                parts, fl, st, rec, base = None, fl0, st0, rec0, "none"
                tot = n0
    if screen and X is not None:
        # screen mode (Oct 22): block-colour base + fix-ups (with match memory), kept only if it pays
        cur_bytes = (len(parts["data"]) if parts is not None else 0) + sum(map(len, st))
        def score(nb, r):
            if smallest or X <= 2:
                return nb
            m = np.mean((r.astype(np.float64) - img) ** 2)
            return nb / 1.2 ** (10 * np.log10(255 * 255 / max(m, 1e-9)))
        best_s = None if base == "blocks" else score(cur_bytes, rec)
        for N in (16, 8):
            grid, flat = block_colours(img, N)
            payload = blocks_payload(grid, N)
            nb, flb, stb, recb = _fix_layer(img, X, flat, bond, strips, screen=True)
            sc = score(len(payload) + nb, recb)
            if best_s is None or sc < best_s:
                best_s = sc
                parts = dict(kind="blocks", data=payload, cur=flat, d=None, gstrength=0, N=N)
                fl, st, rec = flb, stb, recb
    worst = int(np.abs(rec.astype(np.int16) - img).max())
    if X is not None:
        assert worst <= X, "promise broken (bug)"
    # ---- write the file
    Xb = 255 if X is None else X
    blocks = parts is not None and parts.get("kind") == "blocks"
    split = bool(levels_split and parts is not None and not blocks)
    extras = (1 if (parts and teacher is not None and not blocks) else 0) | (2 if (parts and parts["gstrength"]) else 0) | (4 if split else 0)
    base_kind = 0 if parts is None else (2 if blocks else 1)
    version = 3 if (blocks or (fl & (B.F_MATCH | B.F_MATCH0 | B.F_MATCHPX))) else 2   # older readers refuse v3 (never misread)
    head = struct.pack(">IIBBBHHBB", w, h, ch, version, Xb, fl, strips, base_kind, extras)
    if X == 0:
        prom = "exact: every pixel identical to the original"
    elif X is not None:
        prom = f"every pixel within {X}/255 of the original"
    else:
        prom = f"no fix layer; the encoder measured every pixel within {worst}/255 of the original"
    body = _chunk("HEAD", head) + _chunk("PROM", prom.encode())
    if extras & 2:
        body += _chunk("LOOK", b"texture synthesized (Shio grain) - not measured detail")
    bmaps = []
    if blocks:
        body += _chunk("BLKS", parts["data"])
        if X is not None and strips:
            bmaps.append((255, tile_max(_worst(parts["cur"], img))))
    elif parts is not None:
        steps = parts["steps"]
        bh = struct.pack(">BbBB", LEVELS, RHO, quality_value(parts["d"]), len(steps)) + steps.astype(">u2").tobytes()
        if split:
            groups, rec_s = B.wavelet_encode_split(img, steps, LEVELS, THETA, RHO)
            assert (rec_s == parts["rec"]).all(), "split base differs (bug)"
            ng = len(groups)
            whole = []
            for k in range(1, ng):
                e = _worst(B.wavelet_decode_split(groups, k, img.shape, steps, LEVELS, RHO), img)
                whole.append(int(min(255, e.max())))
                if k >= ng - 2:
                    bmaps.append((k, tile_max(e)))
            body += _chunk("BASP", bh + struct.pack(">B", ng) + bytes(whole) + struct.pack(">B", TILE))
            for g, data in enumerate(groups):
                body += _chunk("BLVL", struct.pack(">B", g) + data)
        else:
            body += _chunk("BASE", bh + parts["data"])
        if X is not None and (split or strips):
            bmaps.append((255, tile_max(_worst(parts["cur"], img))))
        if teacher is not None:
            body += _chunk("TCHR", bytes.fromhex(teacher.model_id) + os.path.basename(getattr(teacher, "name", "teacher")).encode())
        if parts["gstrength"]:
            gl = parts["glevels"]
            gm = B.ints_encode(gl.ravel(), gl.shape[1])
            body += _chunk("GRAN", struct.pack(">BIHH", parts["gstrength"], parts["seed"], gl.shape[0], gl.shape[1]) + gm)
    if bmaps:
        body += _chunk("BBND", _bound_map_chunk(bmaps))
    for i, s in enumerate(st):
        body += _chunk("STRP", struct.pack(">H", i) + s)
    if meta:
        body += _chunk("META", "\n".join(f"{k}={v}" for k, v in meta.items()).encode("utf-8"))
    blob = SIG + body + _chunk("END ", b"")
    info = dict(bytes=len(blob), base=len(parts["data"]) if parts else 0, fixes=sum(map(len, st)),
                d=parts["d"] if parts else None, worst=worst, flags=fl, grain=parts["gstrength"] if parts else 0,
                base_kind=["none", "wavelet", "blocks"][base_kind], match=bool(fl & (B.F_MATCH | B.F_MATCH0 | B.F_MATCHPX)),
                block_size=parts.get("N") if blocks else None)
    return blob, rec, info


# ----------------------------------------------------------------------------------- decode
def decode(blob, model_dirs=None):
    """Returns (picture, known_mask, info). Unknown strips are grey and known_mask is 0 there."""
    chunks, complete = read_chunks(blob)
    if chunks and chunks[0][0] == "HEAD" and len(chunks[0][1]) == 13:      # version 1 file
        return _decode_v1(blob)
    byname = {}
    strips = {}
    levels_got = {}
    for kind, data, ok in chunks:
        if kind == "STRP":
            if ok and len(data) >= 2:
                strips[struct.unpack(">H", data[:2])[0]] = data[2:]
            continue
        if kind == "BLVL":
            if ok and len(data) >= 1:
                levels_got[data[0]] = data[1:]
            continue
        if kind == "BBND":            # optional: a damaged bound map only makes the bounds looser
            if ok:
                byname[kind] = data
            continue
        if not ok:
            raise ValueError(f"chunk {kind.strip()} failed its check: refusing the file (never wrong)")
        byname[kind] = data
    if "HEAD" not in byname:
        raise ValueError("missing HEAD chunk")
    w, h, ch, ver, Xb, fl, srows, base_kind, extras = struct.unpack(">IIBBBHHBB", byname["HEAD"])
    if ver not in (2, 3):
        raise ValueError(f"unknown version {ver}: refusing (never wrong)")
    if base_kind > 2 or (fl >> 11):
        raise ValueError("this file uses a newer BH feature than this reader knows: refusing (never wrong)")
    shape = (h, w) if ch == 1 else (h, w, ch)
    cur = None
    bmaps = _read_bound_maps(byname["BBND"]) if "BBND" in byname else {}
    base_info = dict(width=w, height=h, channels=ch, version=2, X=None if Xb == 255 else Xb,
                     promise=byname.get("PROM", b"").decode(), look=byname.get("LOOK", b"").decode(),
                     base=["none", "wavelet", "blocks"][base_kind], teacher=bool(extras & 1), grain=bool(extras & 2),
                     match=bool(fl & (B.F_MATCH | B.F_MATCH0 | B.F_MATCHPX)),
                     complete=complete, meta=byname.get("META", b"").decode(), levels_split=bool(extras & 4))
    if base_kind == 1 and extras & 4:
        if "BASP" not in byname:
            raise ValueError("missing BASP chunk")
        bd = byname["BASP"]
        levels, rho, qv, ns = struct.unpack(">BbBB", bd[:4])
        steps = np.frombuffer(bd[4:4 + 2 * ns], ">u2").astype(np.int32)
        ng = bd[4 + 2 * ns]
        whole = list(bd[5 + 2 * ns:5 + 2 * ns + ng - 1])
        groups = [levels_got.get(g) for g in range(ng)]
        ngood = next((g for g in range(ng) if groups[g] is None), ng)
        if ngood == 0:
            raise ValueError("the coarsest level (LL) of the base is lost: nothing true to show, refusing (never wrong)")
        cur = B.wavelet_decode_split(groups, ngood, shape, steps, levels, rho)
        if ngood < ng:
            bound = whole[ngood - 1]
            tiles = bmaps.get(ngood)
            info = dict(base_info, partial=True, levels_received=ngood, levels_total=ng, bound=bound,
                        bound_tiles=tiles, strips=0, lost_strips=[],
                        status=f"PARTIAL: {ng - ngood} of {ng} base levels lost; blurry but true: every pixel within "
                               f"{bound}/255" + (" (tighter per 32x32 area, see bound_tiles)" if tiles is not None else ""))
            return cur, np.full((h, w), 2, np.uint8), info
    elif base_kind == 2:
        if "BLKS" not in byname:
            raise ValueError("missing BLKS chunk")
        cur = blocks_decode(byname["BLKS"], shape)
    elif base_kind == 1:
        if "BASE" not in byname:
            raise ValueError("missing BASE chunk")
        bd = byname["BASE"]
        levels, rho, qv, ns = struct.unpack(">BbBB", bd[:4])
        steps = np.frombuffer(bd[4:4 + 2 * ns], ">u2").astype(np.int32)
        cur = B.wavelet_decode(bd[4 + 2 * ns:], shape, steps, levels, rho)
    if base_kind == 1:
        if extras & 1:
            mid = byname.get("TCHR", b"")[:32].hex()
            net = find_model(mid, model_dirs)
            if net is None:
                raise ValueError(f"this picture needs teacher model {mid[:16]}... which isn't in the model folder: "
                                 "refusing rather than showing a wrong picture")
            cur = net.apply(cur, qv)
        if extras & 2:
            gd = byname["GRAN"]
            gs, seed, gr, gc = struct.unpack(">BIHH", gd[:9])
            gl = B.ints_decode(gd[9:], gr * gc, gc).reshape(gr, gc)
            cur = G.apply(cur, gl, gs, seed)
    nstrip = 0 if Xb == 255 else (1 if srows == 0 or srows >= h else -(-h // srows))
    if Xb == 255:
        rec, known = cur, np.ones((h, w), np.uint8)
    else:
        lst = [strips.get(i) for i in range(nstrip)]
        rec, known = B.pixel_decode(lst, shape, Xb, fl, base=cur, strip_rows=srows)
    lost = [i for i in range(nstrip) if i not in strips]
    info = dict(base_info, strips=nstrip, lost_strips=lost, partial=False, bound=None, bound_tiles=None)
    if lost and cur is not None and 255 in bmaps:
        # a lost fix-up strip shows the base there, with the encoder's measured bound for each 32x32 area
        tiles = bmaps[255]
        known = known.copy()
        known[known == 0] = 2
        rows = np.zeros(h, bool)
        sr = srows if 0 < srows < h else h
        for i in lost:
            rows[i * sr:(i + 1) * sr] = True
        tb = tiles[np.unique(np.nonzero(rows)[0] // TILE)]
        info.update(bound=int(tb.max()), bound_tiles=tiles,
                    status=f"strips {lost} lost: shown from the base, every pixel there within {int(tb.max())}/255 "
                           f"(rest within {Xb})")
    return rec, known, info


def _decode_v1(blob):
    import ctypes, subprocess
    src = os.path.join(HERE, "bhi_v1_core.c"); lib = os.path.join(HERE, "libbhi_v1" + (".dll" if sys.platform == "win32" else ".so"))
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        subprocess.run([os.environ.get("CC", "gcc"), "-O2", "-shared", "-fPIC", "-o", lib, src], check=True)
    L = ctypes.CDLL(lib)
    chunks, complete = read_chunks(blob)
    c = {}
    for kind, data, ok in chunks:
        if not ok:
            raise ValueError(f"chunk {kind!r} failed its check: file is damaged, refusing to show it")
        c[kind] = data
    w, h, ch, mode, X, bond, coder = struct.unpack(">IIBBBBB", c["HEAD"])
    out = np.zeros((h, w, ch) if ch == 3 else (h, w), np.uint8)
    d = np.frombuffer(c["DATA"], np.uint8).copy()
    L.bhi_decode(ctypes.c_void_p(d.ctypes.data), ctypes.c_size_t(len(d)), w, h, ch, X, bond, ctypes.c_void_p(out.ctypes.data))
    return out, np.ones((h, w), np.uint8), dict(width=w, height=h, channels=ch, version=1, X=X,
                                                 promise=c.get("PROM", b"").decode(), look="", lost_strips=[])


def grey_unknown(px, known):
    """For viewing: unknown pixels shown as a grey checker so nobody reads them as real."""
    out = px.copy()
    if known.all():
        return out
    yy, xx = np.mgrid[0:known.shape[0], 0:known.shape[1]]
    chk = np.where(((yy // 8 + xx // 8) % 2) == 0, 112, 144).astype(np.uint8)
    m = known == 0
    if out.ndim == 3:
        out[m] = chk[m][:, None]
    else:
        out[m] = chk[m]
    return out


def load_image(path):
    im = Image.open(path)
    if im.mode in ("L", "I;16", "1", "P") and im.mode != "P":
        return np.array(im.convert("L"))
    return np.array(im.convert("RGB"))


def main(argv):
    if len(argv) < 2 or argv[0] not in ("encode", "decode", "info"):
        print(__doc__); return 1
    def opt(name, default=None, cast=str):
        return cast(argv[argv.index(name) + 1]) if name in argv else default
    dirs = [opt("--models")] if "--models" in argv else None
    if argv[0] == "encode":
        px = load_image(argv[1])
        X = opt("--x", None, int)
        q = opt("--quality", None, float)
        if X is None and q is None:
            X = 0
        teacher = None
        if "--teacher" in argv:
            import bh_teacher_np as T
            teacher = T.load_bhm(opt("--teacher")); teacher.name = os.path.basename(opt("--teacher"))
        blob, rec, info = encode(px, X, base=opt("--base", "auto"), quality=q, teacher=teacher, grain=(0 if "--grain" not in argv else (2 if argv[argv.index("--grain") + 1:argv.index("--grain") + 2] == ["2"] else 1)),
                                 strips=opt("--strips", 64 if "--survive" in argv else 0, int), bond="--no-bond" not in argv,
                                 meta={"source": os.path.basename(argv[1])}, verbose="-v" in argv, smallest="--smallest" in argv,
                                 levels_split=("--levels" in argv or "--survive" in argv), screen="--no-screen" not in argv)
        open(argv[2], "wb").write(blob)
        npx = px.shape[0] * px.shape[1]
        print(f"{argv[2]}: {len(blob):,} bytes ({8 * len(blob) / npx:.2f} bits per pixel); base {info['base_kind']} "
              f"{info['base']:,}, fixes {info['fixes']:,}" + (" (match memory)" if info["match"] else "") +
              f"; worst pixel off by {info['worst']}")
    else:
        blob = open(argv[1], "rb").read()
        px, known, info = decode(blob, dirs)
        if argv[0] == "decode":
            Image.fromarray(grey_unknown(px, known)).save(argv[2])
            print(f"{argv[2]}: {info['width']}x{info['height']}; {info['promise']}" +
                  (f"; {info['look']}" if info.get("look") else "") +
                  (f"; {info['status']}" if info.get("status") else
                   (f"; LOST strips {info['lost_strips']} shown grey" if info.get("lost_strips") else "")))
        else:
            print(f"{argv[1]}: {len(blob):,} bytes")
            for k, v in info.items():
                print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
