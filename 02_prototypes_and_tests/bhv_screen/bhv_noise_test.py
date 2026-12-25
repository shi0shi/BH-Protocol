"""Noisy screen video: can BH keep the promise AND not pay for the noise?"""
import time, numpy as np
import bhv_screen as v
t0 = time.time()
clean = np.load("clip.npy")[:40]
rng = np.random.default_rng(1)
noisy = np.clip(np.rint(clean + rng.normal(0, 1.5, clean.shape)), 0, 255).astype(np.uint8)
n, H, W = noisy.shape
out = [f"Noisy screen video: the first 40 frames of the test clip + camera-like noise (each pixel wiggles about +-1.5, up to ~6)",
       f"BH's noise meter says: noise about +-{v.noise_level(noisy):.2f}  -> a promise of about 3x that (~5) lets noise go free", ""]
rows = []
for X in (4, 6, 8):
    p1, d1, _ = v.encode_clip_promise(noisy, X) if X == 8 else (None, None, None)   # first try: snap and send
    p2, d2, _ = v.encode_clip_center(noisy, X)                      # sends the center of the noise
    for p, d in ((p1, d1), (p2, d2)):
        if p is None:
            continue
        assert np.abs(d.astype(int) - noisy).max() <= X
        assert np.array_equal(v.decode_clip(p, H, W), d)
    rows.append((X, sum(map(len, p1)) if p1 else None, sum(map(len, p2)), len(p2[0]), np.mean([len(x) for x in p2[20:]])))
    print(rows[-1], flush=True)
curves = {}
for name, fn, qs, ext in (("H.264", v.X264, range(0, 30), "h264"), ("AV1 screen", v.AV1, range(0, 41, 4), "ivf")):
    curves[name] = []
    for q in qs:
        size, dec = v.ffmpeg_size(noisy, fn(q), ext)
        curves[name].append((size, v.worst(dec, noisy)))
out.append(f"{'promise X':>10}{'BH snap':>11}{'BH center':>11}{'H.264':>11}{'AV1':>11}   BH center: first frame / later frames avg")
for X, a, b, k, later in rows:
    best = {nm: min([s for s, w in c if w <= X], default=None) for nm, c in curves.items()}
    cells = "".join(f"{(f'{best[nm]:,}' if best[nm] else 'never'):>11}" for nm in curves)
    out.append(f"{X:>10}{(f'{a:,}' if a else '-'):>11}{b:>11,}{cells}   {k:,} B / {later:,.0f} B")
out += ["", "All sizes in bytes for the whole 40-frame clip. Every BH result checked: NO pixel of ANY frame is more",
        "than X away from the real (noisy) frame, and the decoder rebuilds exactly what the sender expected.",
        "H.264 / AV1 = the smallest file that keeps every pixel within X.", f"({time.time() - t0:.0f} s)"]
open("bhv_noise_results.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
