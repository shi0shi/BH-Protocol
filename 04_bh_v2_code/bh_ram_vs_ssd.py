"""bh_ram_vs_ssd.py - how fast can the trainer get its training patches from the SSD, and from RAM?  (numpy only, no GPU, ~2 min)

Why: the trainer cuts 32 random 96x96 patches every step. This test does exactly that, from
  (1) the picture cache on the SSD (memory-mapped, the way the trainer reads it by default), first time ("cold") and again ("warm"),
  (2) the same pictures loaded into normal memory.
It prints how many milliseconds one batch takes. Compare that to the time of one training step in your log
(seconds per 500 steps / 500): if a batch takes 3 ms and a step takes 150 ms, the disk is NOT what slows training.

  python bh_ram_vs_ssd.py                      # uses teacher_cache next to this file (made by bh_teacher_train.py)
  python bh_ram_vs_ssd.py --cache D:\\bh\\cache  # another cache folder
  python bh_ram_vs_ssd.py --synthetic 2        # no cache yet: makes 2 GB of test pictures, tests, deletes them

Note: Windows keeps recently read files in free RAM ("file cache"), so after the first pass the SSD mode is often
already served from RAM. That is the 'warm' line. The 'cold' line is the honest SSD number (best on a freshly started PC).
"""
import argparse
import glob
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def ram_now_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return float("nan")


def make_synthetic(folder, gb):
    h, w, per = 360, 640, 50                                   # one file = 50 planes of 640x360 = 11.5 MB
    rng = np.random.default_rng(1)
    n = max(2, int(gb * 1e9 / (h * w * per)))
    paths = []
    for i in range(n):
        p = os.path.join(folder, f"synth_{i:04d}.npy")
        np.save(p, rng.integers(0, 256, (per, h, w), dtype=np.uint8))
        paths.append(p)
    return paths


def bench(arrs, batches, rng, patch=96, batch=32):
    """Cut `batches` batches of random patches (like PatchSampler.batch); returns ms per batch."""
    t0 = time.perf_counter(); chk = 0
    for _ in range(batches):
        for _ in range(batch):
            a = arrs[rng.integers(len(arrs))]
            i = rng.integers(a.shape[0]); y0 = rng.integers(0, a.shape[1] - patch + 1); x0 = rng.integers(0, a.shape[2] - patch + 1)
            chk += int(np.ascontiguousarray(a[i, y0:y0 + patch, x0:x0 + patch])[0, 0])    # really touch the bytes
    return 1000 * (time.perf_counter() - t0) / batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "teacher_cache"))
    ap.add_argument("--synthetic", type=float, default=0, help="GB of made-up pictures instead of your cache")
    ap.add_argument("--max-gb", type=float, default=12, help="most data to use (so a 20 GB cache doesn't fill your RAM in this test)")
    ap.add_argument("--batches", type=int, default=300)
    a = ap.parse_args()

    tmp = None
    if a.synthetic:
        tmp = tempfile.mkdtemp(prefix="bh_ramtest_", dir=a.cache if os.path.isdir(a.cache) else None)
        print(f"making {a.synthetic:.1f} GB of test pictures in {tmp} ...", flush=True)
        paths = make_synthetic(tmp, a.synthetic)
    else:
        paths = sorted(glob.glob(os.path.join(a.cache, "*.npy")))
        if not paths:
            sys.exit(f"no .npy files in {a.cache} - run bh_teacher_train.py once first, or use --synthetic 2")
    use, tot = [], 0
    for p in paths:
        sz = os.path.getsize(p)
        if tot + sz > a.max_gb * 1e9 and use:
            break
        use.append(p); tot += sz
    print(f"testing on {len(use)} files, {tot / 1e9:.1f} GB (of {len(paths)} files found)\n")
    rng = np.random.default_rng(0)
    out = []

    arrs = [np.load(p, mmap_mode="r") for p in use]
    arrs = [x for x in arrs if x.ndim == 3 and x.shape[1] >= 96 and x.shape[2] >= 96]
    if not arrs:
        sys.exit("no pictures big enough in those files")
    ms = bench(arrs, a.batches, rng)
    out.append(("SSD, first pass (cold)", ms))
    ms = bench(arrs, a.batches, rng)
    out.append(("SSD, second pass (warm: file cache)", ms))
    del arrs

    t0 = time.perf_counter()
    r0 = ram_now_gb()
    arrs = [np.load(p) for p in use]
    t_load = time.perf_counter() - t0
    arrs = [x for x in arrs if x.ndim == 3 and x.shape[1] >= 96 and x.shape[2] >= 96]
    ms = bench(arrs, a.batches, rng)
    out.append(("RAM (loaded into memory)", ms))
    print(f"loading {tot / 1e9:.1f} GB into RAM took {t_load:.1f} s ({tot / 1e9 / max(t_load, 1e-9):.2f} GB/s); "
          f"program memory now {ram_now_gb():.1f} GB (was {r0:.1f} GB)\n")

    print(f"{'where the pictures are':40s} {'ms per batch of 32 patches':>28s}")
    for name, ms in out:
        print(f"{name:40s} {ms:28.2f}")
    cold, warm, ram = out[0][1], out[1][1], out[2][1]
    print(f"\nSSD cold is {cold / ram:.1f}x the time of RAM; warm is {warm / ram:.1f}x.")
    print("Compare with ONE training step in your log (seconds per 500 steps / 500, x 1000 for ms).")
    print("If a batch takes a few ms and a step takes 100+ ms, SSD vs RAM changes the training time by only a few percent.")
    if tmp:
        for p in glob.glob(os.path.join(tmp, "*.npy")):
            os.remove(p)
        os.rmdir(tmp)


if __name__ == "__main__":
    main()
