"""bh_grain.py - Shio grain for BH pictures (looks-real texture), integer-only so every decoder makes the same grain.

Shio's rules (Notes §78), as built here:
  1. BLEND: grain is a seeded noise field blended with its neighbours (3x3 [1 2 1] filter), so it is soft
  2. STRENGTH: one strength number per picture, tuned so the detail level lands at the original's level (100%)
  3. NO GRAIN IN DARK SHADOWS: pixels darker than 15% brightness (luma < 38) get none
  4. NO GRAIN ON SHAPES / FLAT THINGS: a 16x16 block gets grain only if the base lost real detail there;
     where the base kept almost all of the detail (clean edges, shapes, text) the block gets level 0
In .bhi v2 the grain is added BEFORE the promise fix-up layer, so a grained picture still keeps the promise
"never off by more than X". The file says "texture synthesized" so nobody mistakes grain for measured detail.
"""
import numpy as np

BS = 16
SHADOW = 38


def noise_field(h, w, seed):
    """Seeded noise in about -128..127 for every pixel (plus a 1-pixel border). Same in C, Python and JavaScript."""
    y, x = np.mgrid[0:h + 2, 0:w + 2].astype(np.uint32)
    with np.errstate(over="ignore"):
        v = (x * np.uint32(0x9E3779B1)) ^ (y * np.uint32(0x85EBCA77)) ^ np.uint32((seed * 0xC2B2AE3D) & 0xFFFFFFFF)
        v ^= v >> np.uint32(16); v *= np.uint32(0x7FEB352D); v ^= v >> np.uint32(15)
        v *= np.uint32(0x846CA68B); v ^= v >> np.uint32(16)
    return ((v & 255).astype(np.int32) + ((v >> 8) & 255).astype(np.int32) - 255) >> 1


def blended(h, w, seed):
    n = noise_field(h, w, seed)
    s = (n[:-2, :-2] + 2 * n[:-2, 1:-1] + n[:-2, 2:] + 2 * n[1:-1, :-2] + 4 * n[1:-1, 1:-1] + 2 * n[1:-1, 2:] +
         n[2:, :-2] + 2 * n[2:, 1:-1] + n[2:, 2:])
    return s >> 4


def luma(img):
    if img.ndim == 2:
        return img.astype(np.int32)
    i = img.astype(np.int32)
    return (i[..., 0] + 2 * i[..., 1] + i[..., 2]) >> 2


def apply(cur, levels, strength, seed):
    """cur: uint8 picture (base after teacher). levels: (ceil(h/16), ceil(w/16)) ints 0-7. Returns grained uint8."""
    h, w = cur.shape[:2]
    g = blended(h, w, seed)
    lv = np.repeat(np.repeat(np.asarray(levels, np.int32), BS, 0), BS, 1)[:h, :w]
    gv = (g * (int(strength) * lv)) >> 10
    gv[luma(cur) < SHADOW] = 0
    if cur.ndim == 3:
        gv = gv[..., None]
    return np.clip(cur.astype(np.int32) + gv, 0, 255).astype(np.uint8)


def _detail_map(y):
    y = y.astype(np.float64)
    p = np.pad(y, 1, mode="edge")
    box = sum(p[i:i + y.shape[0], j:j + y.shape[1]] for i in range(3) for j in range(3)) / 9.0
    return (y - box) ** 2


def detail(img):
    return float(_detail_map(luma(img)).mean())


def _block_mean(m):
    h, w = m.shape
    H, W = -(-h // BS), -(-w // BS)
    p = np.zeros((H * BS, W * BS)); c = np.zeros_like(p)
    p[:h, :w] = m; c[:h, :w] = 1
    return p.reshape(H, BS, W, BS).sum((1, 3)) / np.maximum(c.reshape(H, BS, W, BS).sum((1, 3)), 1)


def _block_count(m):
    h, w = m.shape
    H, W = -(-h // BS), -(-w // BS)
    p = np.zeros((H * BS, W * BS)); p[:h, :w] = m
    return p.reshape(H, BS, W, BS).sum((1, 3))


def choose(orig, cur, seed=1, X=None, slack=0):
    """Encoder side: pick the level map (rules 3 + 4) and the strength (rule 2). Returns (levels, strength).
    With a promise X: grain only goes where it fits inside the promise (a block whose grain would push more than
    `slack` extra pixels past X gets a lower level). slack 0 = grain level 1 (nearly free: +1-6% bytes, a little
    texture); slack 4 = grain level 2 (much more texture, costs extra fix-ups: about +8-50% bytes)."""
    do = _block_mean(_detail_map(luma(orig))); dc = _block_mean(_detail_map(luma(cur)))
    missing = np.maximum(do - dc, 0)
    shapes = dc >= 0.85 * do                      # rule 4: the base already kept this block's detail
    unit = max(1.0, np.percentile(np.sqrt(missing), 95) / 6.0)
    lv = np.clip(np.round(np.sqrt(missing) / unit), 0, 7).astype(np.int32)
    lv[shapes | (missing < 1.0)] = 0
    if not lv.any():
        return lv, 0
    target = detail(orig)
    best, bs = None, 0
    for s in range(4, 256, 4):
        d = detail(apply(cur, lv, s, seed))
        err = abs(d - target)
        if best is None or err < best:
            best, bs = err, s
        if d > target * 1.05:
            break
    if X is not None and bs:
        o = orig.astype(np.int32)
        before = _block_count((np.abs(cur.astype(np.int32) - o) > X).reshape(o.shape[0], o.shape[1], -1).any(2))
        for _ in range(8):
            g = apply(cur, lv, bs, seed)
            after = _block_count((np.abs(g.astype(np.int32) - o) > X).reshape(o.shape[0], o.shape[1], -1).any(2))
            worse = (after > before + slack) & (lv > 0)
            if not worse.any():
                break
            lv = np.where(worse, lv - 1, lv)
    return lv, bs
