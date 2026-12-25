"""BHV on a REAL screen recording (75 screenshots, 1024x768, 5 per second), grayscale."""
import io
import time

import numpy as np
from PIL import Image

import bhv_screen as v

t0 = time.time()
g = np.load("realcap/cap_gray.npy")
n, H, W = g.shape
out = [f"REAL screen recording: {n} screenshots, {W}x{H}, 5 per second (browser search + typing, image results,",
       f"switching to another window). Grayscale. Raw = {g.size:,} bytes.", ""]


def png_size(f):
    b = io.BytesIO()
    Image.fromarray(f).save(b, "PNG", optimize=True)
    return len(b.getvalue())


png = sum(png_size(f) for f in g)
res = {}
for X in (0, 4):
    p, d, s = (v.encode_clip(g) if X == 0 else v.encode_clip_promise(g, X))
    assert np.abs(d.astype(int) - g).max() <= X
    assert np.array_equal(v.decode_clip(p, H, W), d)
    nb = sum(map(len, p)) + 2 * len(p)
    res[X] = (nb, [len(x) for x in p], s)
    print("BH", X, nb, f"{time.time() - t0:.0f}s", flush=True)
np.save("realcap/bh_sizes.npy", np.array(res[0][1]))
curves = {}
for name, fn, qs, ext in (("H.264", v.X264, range(0, 26), "h264"), ("AV1 screen", v.AV1, range(0, 25, 4), "ivf")):
    curves[name] = []
    for q in qs:
        size, dec = v.ffmpeg_size(g, fn(q), ext)
        curves[name].append((q, size, v.worst(dec, g), v.psnr(g, dec)))
        print(name, q, size, curves[name][-1][2], f"{time.time() - t0:.0f}s", flush=True)
bh0, bh4 = res[0][0], res[4][0]
s = res[0][2]
t8 = s[:6].sum()
out.append(f"BH exact:       {bh0:>10,} bytes  ({g.size / bh0:,.0f}x smaller than raw)  first frame {res[0][1][0]:,} B")
out.append(f"BH promise X=4: {bh4:>10,} bytes  ({g.size / bh4:,.0f}x smaller than raw)")
out.append(f"   blocks after frame 0: same {s[0] / t8:.1%}  moved {s[1] / t8:.1%}  flat {s[2] / t8:.1%}  "
           f"palette {s[3] / t8:.1%}  pixels {s[4] / t8:.1%}  split {s[5] / t8:.1%}")
out.append("")
out.append(f"{'EXACT (every pixel true)':<40}{'bytes':>11}   BH is")
out.append(f"{'PNG, every screenshot on its own':<40}{png:>11,}   {bh0 / png:.2f}x")
for name in curves:
    q, size, w, _ = curves[name][0]
    assert w == 0
    out.append(f"{name + ' lossless':<40}{size:>11,}   {bh0 / size:.2f}x")
out.append("")
out.append(f"{'NEVER OFF BY MORE THAN 4':<40}{'bytes':>11}   BH is")
for name in curves:
    ok = [size for q, size, w, _ in curves[name] if w <= 4]
    out.append(f"{name + ' (smallest that keeps it)':<40}{min(ok):>11,}   {bh4 / min(ok):.2f}x")
out.append("")
out.append(f"{'SQUEEZED TO BH-EXACT SIZE (not exact)':<40}{'bytes':>11}{'dB':>7}{'worst':>7}")
for name in curves:
    fit = [c for c in curves[name] if c[1] <= bh0]
    if fit:
        q, size, w, db = max(fit, key=lambda c: c[1])
        out.append(f"{name:<40}{size:>11,}{db:>7.1f}{w:>7}")
    else:
        out.append(f"{name:<40}  (its smallest tested file is still bigger than BH exact)")
out += ["", "BH is: below 1.00x = BH is smaller.  worst = biggest error on any pixel of any frame (0-255).",
        f"({time.time() - t0:.0f} s)"]
open("bhv_real_results.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
