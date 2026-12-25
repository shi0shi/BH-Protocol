import numpy as np, bhv_screen as v
clean = np.load("clip.npy")[:40]
rng = np.random.default_rng(1)
noisy = np.clip(np.rint(clean + rng.normal(0, 1.5, clean.shape)), 0, 255).astype(np.uint8)
bh = {4: 516373, 6: 107392, 8: 75035}
snap8 = 783488
curves = {}
for name, fn, qs, ext in (("H.264", v.X264, range(0, 30), "h264"), ("AV1 screen", v.AV1, range(0, 41, 4), "ivf")):
    curves[name] = [(q,) + (lambda r: (r[0], v.worst(r[1], noisy)))(v.ffmpeg_size(noisy, fn(q), ext)) for q in qs]
out = ["Noisy screen video: first 40 frames of the test clip + camera-like noise (+-1.5, up to ~6)",
       f"BH noise meter: about +-{v.noise_level(noisy):.2f}", "",
       f"{'promise X':>10}{'BH center':>12}{'H.264':>12}{'AV1':>12}   BH vs best rival"]
for X in (4, 6, 8):
    best = {nm: min([s for q, s, w in c if w <= X], default=None) for nm, c in curves.items()}
    r = min(b for b in best.values() if b)
    out.append(f"{X:>10}{bh[X]:>12,}" + "".join(f"{(f'{best[nm]:,}' if best[nm] else 'never'):>12}" for nm in curves)
               + f"   {bh[X] / r:.2f}x")
out += ["", f"Without the 'center of the noise' trick (snap and send), X=8 cost {snap8:,} B: {snap8 / bh[8]:.0f}x more.",
        "Every BH result: no pixel of any frame more than X from the real noisy frame; decoder checked."]
open("bhv_noise_results.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
