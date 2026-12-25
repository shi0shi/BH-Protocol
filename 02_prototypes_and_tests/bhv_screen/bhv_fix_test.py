"""COPY + FIX: does it make BHV stronger on a movie and on the real screen recording?"""
import time, numpy as np
import bhv_screen as v
t0 = time.time()
out = []

def bh(frames, X, fix):
    p, d, s = v.encode_clip_fix(frames, X) if fix else (v.encode_clip(frames) if X == 0 else v.encode_clip_promise(frames, X))
    assert np.abs(d.astype(int) - frames).max() <= X
    assert np.array_equal(v.decode_clip(p, *frames.shape[1:], X=X, fix=fix), d)
    return sum(map(len, p)) + 2 * len(p), d

mv = np.load("movie_gray.npy")
n, H, W = mv.shape
out += [f"MOVIE (animated film, camera moves and cuts): {n} frames, {W}x{H}, 24 fps, grayscale. Raw {mv.size:,} B", ""]
bhs = {}
for X in (0, 2, 4, 8):
    bhs[X] = {"old": bh(mv, X, False)[0] if X in (0, 4) else None, "fix": bh(mv, X, True)[0]}
    print("movie", X, bhs[X], f"{time.time() - t0:.0f}s", flush=True)
curves = {}
for name, fn, qs, ext in (("H.264", v.X264, range(0, 31), "h264"), ("AV1", v.AV1, range(0, 41, 2), "ivf")):
    curves[name] = []
    for q in qs:
        size, dec = v.ffmpeg_size(mv, fn(q), ext)
        curves[name].append((q, size, v.worst(dec, mv), v.psnr(mv, dec)))
    print(name, "done", f"{time.time() - t0:.0f}s", flush=True)
out.append(f"{'promise X':>10}{'BH before':>12}{'BH + FIX':>12}{'H.264':>12}{'AV1':>12}   BH+FIX vs best rival")
for X in (0, 2, 4, 8):
    best = {nm: min([c[1] for c in curves[nm] if c[2] <= X], default=None) for nm in curves}
    r = min(b for b in best.values() if b)
    old = bhs[X]["old"]
    out.append(f"{X:>10}{(f'{old:,}' if old else '-'):>12}{bhs[X]['fix']:>12,}{best['H.264']:>12,}{best['AV1']:>12,}"
               f"   {bhs[X]['fix'] / r:.2f}x")
out.append("")
out.append("For comparison, NORMAL video quality (no promise; AV1 picks where to be wrong):")
for nm in curves:
    for target in (45, 50):
        ok = [c for c in curves[nm] if c[3] >= target]
        if ok:
            c = min(ok, key=lambda c: c[1])
            out.append(f"   {nm} at {target} dB: {c[1]:,} B, but worst pixel off by {c[2]}")
out.append("")
g = np.load("realcap/cap_gray.npy")
out.append(f"YOUR SCREEN RECORDING ({g.shape[0]} screenshots, {g.shape[2]}x{g.shape[1]}):")
for X, before, rivals in ((0, 612019, 614540), (4, 389169, 614540)):
    b, _ = bh(g, X, True)
    out.append(f"   promise X={X}: BH before {before:,} B -> BH + FIX {b:,} B   (best rival keeping that promise: {rivals:,} B)"
               f"  = {b / rivals:.2f}x")
    print("screen", X, b, f"{time.time() - t0:.0f}s", flush=True)
out += ["", "All BH results checked: every pixel of every frame within X, decoder rebuilds the same frames.",
        "H.264/AV1 columns = smallest file that keeps every pixel within X.", f"({time.time() - t0:.0f} s)"]
open("bhv_fix_results.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
