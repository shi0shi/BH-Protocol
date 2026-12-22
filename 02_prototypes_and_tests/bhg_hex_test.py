#!/usr/bin/env python3
"""
bhg_hex_test.py - do hexagon grid cells beat square ones?

Same number of cells for every contender (same budget), on three images:
  curves  : a test pattern of circles, rings, rotated bars and a starburst
  hubble  : a crop of the Hubble Deep Field (space theme)
  photo   : the astronaut photo

Contenders (each cell stores one color = the average of its pixels):
  square   : normal square grid
  hex      : hexagon grid (every pixel goes to its nearest hexagon center)
  overlay  : two square grids, the second shifted half a cell, drawn on top of
             each other at 50% opacity (the "overlapping grids" idea), with the
             encoder tuning both grids' colors so the blend matches best

Two ways to draw the cells back:
  flat     : every pixel takes its cell's color (blocky look)
  smooth   : colors blend between neighboring cell centers
             (square: bilinear; hex: triangle blending between 3 centers)

Scores: PSNR in dB (higher = closer to the original) on the whole image and on
edge pixels only (where curves and hard edges are), plus how many cells each
grid needs to reach the same quality.

Run: python3 bhg_hex_test.py      (needs numpy pillow scipy scikit-image)
"""
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.ndimage import binary_dilation, sobel

# ---------------------------------------------------------------------------
# Test images
# ---------------------------------------------------------------------------
def curves_image(n=512, ss=4):
    """Hard edges and curves, drawn at 4x and shrunk (smooth, true edges)."""
    N = n * ss
    im = Image.new("L", (N, N), 30)
    d = ImageDraw.Draw(im)
    c = N // 2
    for k, r in enumerate(range(N // 2 - 40, 60, -int(N * 0.045))):     # rings
        d.ellipse([c - r, c - r, c + r, c + r], fill=220 if k % 2 == 0 else 30)
    for a in range(0, 180, 15):                                       # starburst in a corner
        t = np.radians(a)
        x0, y0 = N * 0.15, N * 0.15
        d.line([(x0 - np.cos(t) * N * .13, y0 - np.sin(t) * N * .13),
                (x0 + np.cos(t) * N * .13, y0 + np.sin(t) * N * .13)], fill=255, width=ss * 2)
    for i, a in enumerate((5, 20, 35, 50)):                           # rotated bars
        bar = Image.new("L", (int(N * .3), int(N * .05)), 255)
        bar = bar.rotate(a, expand=True)
        im.paste(140, (int(N * .62), int(N * (.05 + .08 * i))), bar)
    im = im.resize((n, n), Image.LANCZOS)
    g = np.asarray(im, np.float64)
    return np.stack([g, g * 0.9 + 10, g * 0.7 + 40], -1).clip(0, 255)

def load_images():
    from skimage import data
    hub = data.hubble_deep_field()[180:692, 250:762].astype(np.float64)
    return {"curves": curves_image(), "hubble": hub, "photo": data.astronaut().astype(np.float64)}

def psnr(a, b, mask=None):
    e = (a - np.clip(np.rint(b), 0, 255)) ** 2
    mse = e[mask].mean() if mask is not None else e.mean()
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)

def edge_mask(img):
    g = img.mean(-1)
    mag = np.hypot(sobel(g, 0), sobel(g, 1))
    return binary_dilation(mag > np.percentile(mag, 90), iterations=1)

# ---------------------------------------------------------------------------
# Grids: each returns (cell id per pixel, cell centers (y, x))
# ---------------------------------------------------------------------------
def square_grid(H, W, s):
    ys, xs = np.indices((H, W))
    rows, cols = int(np.ceil(H / s)), int(np.ceil(W / s))
    ids = (ys // s) * cols + (xs // s)
    cy, cx = np.indices((rows, cols))
    centers = np.stack([(cy + .5) * s - .5, (cx + .5) * s - .5], -1).reshape(-1, 2)
    return ids, centers, (rows, cols)

def hex_grid(H, W, s):
    """Pointy-top hexagons with the same area as an s x s square."""
    a = s / np.sqrt(1.5 * np.sqrt(3))            # center-to-corner size
    dx, dy = np.sqrt(3) * a, 1.5 * a
    rows = int(np.ceil(H / dy)) + 2
    cols = int(np.ceil(W / dx)) + 2
    ys, xs = np.indices((H, W)).astype(np.float64)
    best_d, best_id = np.full((H, W), np.inf), np.zeros((H, W), np.int64)
    r0 = np.rint(ys / dy).astype(int)
    for dr in (-1, 0, 1):                         # nearest center among 3 rows -> exact hexagons
        r = np.clip(r0 + dr, 0, rows - 1)
        off = (r % 2) * dx / 2
        c = np.clip(np.rint((xs - off) / dx).astype(int), 0, cols - 1)
        cyy, cxx = r * dy, c * dx + off
        dist = (ys - cyy) ** 2 + (xs - cxx) ** 2
        better = dist < best_d
        best_d[better] = dist[better]
        best_id[better] = (r * cols + c)[better]
    rr, cc = np.indices((rows, cols))
    centers = np.stack([rr * dy, cc * dx + (rr % 2) * dx / 2], -1).reshape(-1, 2).astype(np.float64)
    return best_id, centers, (rows, cols)

def cell_means(img, ids, n=None):
    n = n or ids.max() + 1
    cnt = np.bincount(ids.ravel(), minlength=n)
    means = np.stack([np.bincount(ids.ravel(), img[..., k].ravel(), minlength=n) for k in range(3)], -1)
    used = cnt > 0
    means[used] /= cnt[used, None]
    return means, used

# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------
def flat(means, ids):
    return means[ids]

def smooth_square(means, shape_rc, s, H, W):
    rows, cols = shape_rc
    grid = means.reshape(rows, cols, 3)
    yc, xc = (np.arange(rows) + .5) * s - .5, (np.arange(cols) + .5) * s - .5
    f = RegularGridInterpolator((yc, xc), grid, bounds_error=False, fill_value=None)
    ys, xs = np.indices((H, W))
    return f(np.stack([ys.ravel(), xs.ravel()], -1)).reshape(H, W, 3)

def smooth_hex(means, used, centers, ids, H, W):
    f = LinearNDInterpolator(centers[used], means[used])
    ys, xs = np.indices((H, W))
    out = f(np.stack([ys.ravel(), xs.ravel()], -1)).reshape(H, W, 3)
    bad = np.isnan(out)
    out[bad] = flat(means, ids)[bad]
    return out

def overlay(img, s, iters=8):
    """Two square grids, second shifted by half a cell, blended 50/50.
    The encoder tunes both grids' colors so the blend matches the image."""
    H, W, _ = img.shape
    ys, xs = np.indices((H, W))
    h = s // 2
    rows, cols = int(np.ceil(H / s)), int(np.ceil(W / s))
    rows2, cols2 = int(np.ceil((H + h) / s)), int(np.ceil((W + h) / s))
    idA = (ys // s) * cols + (xs // s)
    idB = ((ys + h) // s) * cols2 + ((xs + h) // s)
    A, _ = cell_means(img, idA)
    B, _ = cell_means(img, idB)
    for _ in range(iters):
        r = img - (A[idA] + B[idB]) / 2
        A += 2 * cell_means(r, idA)[0] * 0.5
        r = img - (A[idA] + B[idB]) / 2
        B += 2 * cell_means(r, idB)[0] * 0.5
    A, B = np.clip(A, 0, 255), np.clip(B, 0, 255)
    n_cells = len(np.unique(idA)) + len(np.unique(idB))
    return (A[idA] + B[idB]) / 2, n_cells

# ---------------------------------------------------------------------------
def run_one(img, s):
    H, W, _ = img.shape
    em = edge_mask(img)
    res = {}
    t0 = time.perf_counter()
    ids, cen, rc = square_grid(H, W, s)
    m, used = cell_means(img, ids, len(cen))
    t_sq = time.perf_counter() - t0
    res["square"] = dict(cells=int(used.sum()), flat=flat(m, ids), smooth=smooth_square(m, rc, s, H, W))
    t0 = time.perf_counter()
    ids, cen, rc = hex_grid(H, W, s)
    m, used = cell_means(img, ids, len(cen))
    t_hex = time.perf_counter() - t0
    res["hex"] = dict(cells=int(used.sum()), flat=flat(m, ids), smooth=smooth_hex(m, used, cen, ids, H, W))
    so = int(round(s * np.sqrt(2)))                     # two grids -> each cell twice as big (same budget)
    ov, n = overlay(img, so)
    res["overlay"] = dict(cells=n, flat=ov, smooth=None)
    for k, v in res.items():
        v["psnr_flat"] = psnr(img, v["flat"])
        v["edge_flat"] = psnr(img, v["flat"], em)
        if v["smooth"] is not None:
            v["psnr_smooth"] = psnr(img, v["smooth"])
            v["edge_smooth"] = psnr(img, v["smooth"], em)
    return res, (t_sq, t_hex)

def cells_for(db, pts):
    """Cells needed to reach `db`, from (cells, dB) points (log-interpolated)."""
    pts = sorted(pts)
    c = np.array([p[0] for p in pts], float); d = np.array([p[1] for p in pts])
    order = np.argsort(d)
    if db < d.min() or db > d.max():
        return None
    return float(np.exp(np.interp(db, d[order], np.log(c[order]))))

def main():
    t_start = time.time()
    ims = load_images()
    sizes = (4, 6, 8, 11, 16)
    print("Same number of cells per row. dB = PSNR (higher = better). 'edges' = only pixels on curves/edges.\n")
    savings = {}
    for name, img in ims.items():
        print(f"=== {name} ({img.shape[1]}x{img.shape[0]}) ===")
        print(f"{'cell':>5}{'cells':>8} | {'FLAT: square':>13}{'hex':>7}{'overlay':>9} | {'edges: sq':>10}{'hex':>7}{'ovl':>7} |"
              f" {'SMOOTH: square':>15}{'hex':>7} | {'edges: sq':>10}{'hex':>7}")
        pts = {"square_f": [], "hex_f": [], "square_s": [], "hex_s": [], "overlay_f": []}
        for s in sizes:
            r, (ts, th) = run_one(img, s)
            sq, hx, ov = r["square"], r["hex"], r["overlay"]
            print(f"{s:>5}{sq['cells']:>8,} | {sq['psnr_flat']:>13.2f}{hx['psnr_flat']:>7.2f}{ov['psnr_flat']:>9.2f} |"
                  f" {sq['edge_flat']:>10.2f}{hx['edge_flat']:>7.2f}{ov['edge_flat']:>7.2f} |"
                  f" {sq['psnr_smooth']:>15.2f}{hx['psnr_smooth']:>7.2f} | {sq['edge_smooth']:>10.2f}{hx['edge_smooth']:>7.2f}",
                  flush=True)
            pts["square_f"].append((sq["cells"], sq["psnr_flat"])); pts["hex_f"].append((hx["cells"], hx["psnr_flat"]))
            pts["square_s"].append((sq["cells"], sq["psnr_smooth"])); pts["hex_s"].append((hx["cells"], hx["psnr_smooth"]))
            pts["overlay_f"].append((ov["cells"], ov["psnr_flat"]))
            if name == "curves" and s == 11:
                save_visual(img, r)
        # cells needed for the same quality, at the middle of the range
        for mode in ("f", "s"):
            mid = np.median([p[1] for p in pts[f"square_{mode}"]])
            a, b = cells_for(mid, pts[f"square_{mode}"]), cells_for(mid, pts[f"hex_{mode}"])
            savings[(name, mode)] = (b / a) if a and b else None
        mid = np.median([p[1] for p in pts["square_f"]])
        a, c = cells_for(mid, pts["square_f"]), cells_for(mid, pts["overlay_f"])
        savings[(name, "o")] = (c / a) if a and c else None
        print()
    print("=== Cells needed for the same quality (hexagon or overlay / square; below 1.00 = fewer cells needed) ===")
    for name in ims:
        f, s, o = savings[(name, "f")], savings[(name, "s")], savings[(name, "o")]
        fmt = lambda v: f"{v:.3f}" if v else "n/a"
        print(f"{name:<8} flat hex {fmt(f)}   smooth hex {fmt(s)}   flat overlay {fmt(o)}")
    _, (ts, th) = run_one(ims["photo"], 8)
    print(f"\nTime to sort 512x512 pixels into cells: square {ts * 1000:.1f} ms, hex {th * 1000:.1f} ms")
    print(f"total time {time.time() - t_start:.0f} s")

def save_visual(img, r, path="bhg_hex_curves.png"):
    y0, x0, c, z = 150, 150, 120, 3
    panels = [("Original", img), ("Square, flat", r["square"]["flat"]), ("Hexagon, flat", r["hex"]["flat"]),
              ("Overlay (2 grids, 50%)", r["overlay"]["flat"]), ("Square, smooth", r["square"]["smooth"]),
              ("Hexagon, smooth", r["hex"]["smooth"])]
    pad, lab, cw = 8, 26, c * z
    canvas = Image.new("RGB", (3 * cw + 4 * pad, 2 * (cw + lab) + 3 * pad), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    from PIL import ImageFont
    font = ImageFont.load_default(size=18)
    for i, (t, im) in enumerate(panels):
        rr, cc = divmod(i, 3)
        x, y = pad + cc * (cw + pad), pad + rr * (cw + lab + pad)
        d.text((x, y + 3), t, fill=(20, 20, 20), font=font)
        crop = np.clip(np.rint(im[y0:y0 + c, x0:x0 + c]), 0, 255).astype(np.uint8)
        canvas.paste(Image.fromarray(crop).resize((cw, cw), Image.NEAREST), (x, y + lab))
    canvas.save(path)
    print(f"   (saved {path})")

if __name__ == "__main__":
    main()
