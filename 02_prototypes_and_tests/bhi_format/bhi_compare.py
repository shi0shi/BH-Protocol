"""bhi_compare.py - .bhi vs PNG, WebP and JPEG (Oct 21, 2026). Run: python bhi_compare.py <frames folder>"""
import io, os, sys, time
import numpy as np
from PIL import Image
from skimage import data
import bhi

def size_png(px):
    b = io.BytesIO(); Image.fromarray(px).save(b, "PNG", optimize=True, compress_level=9); return len(b.getvalue())
def webp(px, lossless=True, q=100):
    b = io.BytesIO(); Image.fromarray(px).save(b, "WEBP", lossless=lossless, quality=q, method=6); return b.getvalue()
def jpeg(px, q):
    b = io.BytesIO(); Image.fromarray(px).save(b, "JPEG", quality=q, subsampling=0); return b.getvalue()
def worst(a, blob):
    r = np.array(Image.open(io.BytesIO(blob)).convert("RGB" if a.ndim == 3 else "L")); return int(np.abs(r.astype(int) - a).max())

folder = sys.argv[1] if len(sys.argv) > 1 else "."
imgs = [("Cat", data.chelsea()), ("Astronaut", data.astronaut()), ("Coffee", data.coffee())]
for f in ("carpet_frame_1080.png", "room_frame_1080.png"):
    imgs.append(("Your video: " + f.split("_")[0], np.array(Image.open(os.path.join(folder, f)).convert("RGB"))))
lines = []
for name, px in imgs:
    h, w = px.shape[:2]; mp = h * w
    t = time.time(); b0 = bhi.encode_array(px, 0); te = time.time() - t
    t = time.time(); r, _ = bhi.decode_bytes(b0); td = time.time() - t
    assert np.array_equal(r, px)
    png = size_png(px); wl = len(webp(px))
    lines.append(f"\n{name} ({w}x{h})   [.bhi encode {te*1000:.0f} ms, decode {td*1000:.0f} ms]")
    lines.append(f"  EXACT     PNG {png:>10,}   WebP-lossless {wl:>10,}   .bhi {len(b0):>10,}   "
                 f"(.bhi = {100*len(b0)/png:.0f}% of PNG, {100*len(b0)/wl:.0f}% of WebP)")
    for X in (2, 4, 8):
        b = bhi.encode_array(px, X)
        # JPEG: highest quality whose file is no bigger than .bhi, and its worst pixel
        best = None
        for q in range(100, 5, -1):
            j = jpeg(px, q)
            if len(j) <= len(b):
                best = (q, len(j), worst(px, j)); break
        jtxt = f"JPEG at same size: q{best[0]}, worst pixel off by {best[2]}" if best else "JPEG can't get that small"
        lines.append(f"  PROMISE X={X}: .bhi {len(b):>10,} ({100*len(b)/png:.0f}% of PNG), worst pixel {X}   |  {jtxt}")
txt = "\n".join(lines); print(txt); open("bhi_compare_results.txt", "w").write(txt + "\n")
