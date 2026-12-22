"""Where do BH's bytes go, and how much smaller with the promise 'never off by more than X'?"""
import math, io, numpy as np
from PIL import Image
import bh_screen_test as t
from bhg_v3_photo import Coder

COST = {}
CUR = ["mode"]
real_symbol = Coder.symbol
def counting_symbol(self, model, s=None):
    if not self.decoding:
        c = model.cum(); COST[CUR[0]] = COST.get(CUR[0], 0) + math.log2(c[-1] / (c[s + 1] - c[s]))
    return real_symbol(self, model, s)
Coder.symbol = counting_symbol
# label each symbol by the model key it uses
real_get = t.Models.get
def labelled_get(self, key, n):
    k = key[0]
    CUR[0] = {"mode": "which kind of block", "ci": "colors", "craw": "colors", "di": "copy pointers", "dyh": "copy pointers",
              "dyl": "copy pointers", "dxh": "copy pointers", "dxl": "copy pointers", "k": "palette indices",
              "pi": "palette indices", "res": "pixel by pixel"}[k]
    return real_get(self, key, n)
t.Models.get = labelled_get

out = []
for name, img in t.screens().items():
    COST.clear()
    st, dec, stats = t.encode(img)
    tot = sum(COST.values()) / 8
    out.append(f"{name}: raw {img.size:,} B -> BH {len(st):,} B  ({img.size / len(st):.1f}x smaller)")
    for k, v in sorted(COST.items(), key=lambda kv: -kv[1]):
        out.append(f"    {k:<22}{v / 8:>8,.0f} B  {v / 8 / tot:>4.0%}")
    # promise X: snap every pixel to a coarser set of shades (never more than X away), then code exactly
    rows = []
    for X in (0, 2, 4, 8):
        step = 2 * X + 1
        q = np.clip(np.rint(img / step) * step, 0, 255).astype(np.uint8)
        q = np.where(np.abs(q.astype(int) - img) > X, np.clip(q.astype(int) - step, 0, 255), q).astype(np.uint8)
        assert np.abs(q.astype(int) - img).max() <= X
        s2, d2, _ = t.encode(q)
        best = {}
        for fmt in ("JPEG", "AVIF", "WEBP"):
            ok = []
            for qq in range(1, 101):
                if fmt == "WEBP" and qq == 100:
                    data, d = t.save(img, "WEBP", lossless=True, quality=100, method=6)
                else:
                    data, d = t.save(img, fmt, quality=qq, **({"method": 6} if fmt == "WEBP" else {}))
                if np.abs(d.astype(int) - img).max() <= X:
                    ok.append(len(data))
            best[fmt] = min(ok) if ok else None
        rows.append((X, len(s2), best))
    out.append(f"  promise 'never off by more than X' (0-255):")
    out.append(f"    {'X':>4}{'BH':>9}{'JPEG':>10}{'AVIF':>10}{'WebP':>10}")
    for X, n, b in rows:
        cells = "".join(f"{(f'{b[f]:,}' if b[f] else 'never'):>10}" for f in ("JPEG", "AVIF", "WEBP"))
        out.append(f"    {X:>4}{n:>9,}{cells}")
    out.append("")
out.append("JPEG/AVIF/WebP column = the smallest file that keeps EVERY pixel within X (lossless counts).")
open("bh_screen_squeeze_results.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
