"""bh_teacher_data.py - builds (original, base) training pairs for the BH teacher. Used by bh_teacher_train.py
(GPU, PyTorch) and bh_teacher_cpu.py (any computer, numpy). No PyTorch needed here.

Oct 22, 2026 (after Shio's first RTX 3090 run):
  * MEMORY: video pairs are now cached as plain .npy files (one file per clip and plane for the originals, one per
    clip, quality and plane for the base) and opened straight from disk (memory-mapped), so a big training set no
    longer has to fit in RAM. The original frames are stored ONCE per clip (before: once per CRF, 4 copies).
    Old .pkl caches are converted the first time they are seen (no H.264 re-encode needed).
  * HONEST TEST: pick_test() spreads the held-back test over every test clip, every base quality and every plane
    (before: the first 40 planes = first test clip, best quality only). test_table() prints the result per quality.
Every pair is still a 3-tuple (original, base, quality value) so old code keeps working; it also carries .clip,
.crf and .plane for the test table.
"""
import math
import os
import pickle

import numpy as np

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".avi", ".webm")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
PLANE_NAMES = ("Y", "U", "V")


class Pair(tuple):
    """(original, base, qv) plus where it came from."""

    def __new__(cls, o, b, q, clip="", crf=0, plane=0):
        t = super().__new__(cls, (o, b, q))
        t.clip, t.crf, t.plane = clip, crf, plane
        return t


def qvalue(kind, level):
    """The quality number the net sees (same formula as bhi2.py / bhv.py)."""
    return int(min(255, round(8 * level))) if kind == "image" else int(min(255, level * 6))


def list_files(folder, exts):
    out = []
    for root, _, files in os.walk(folder):
        out += [os.path.join(root, f) for f in files if f.lower().endswith(exts)]
    return sorted(out)


def _stem(f, size, frames_per_clip, base):
    return f"{os.path.basename(f)}_{size[0]}x{size[1]}_{frames_per_clip}_{base}"


def _npy_paths(cache, stem, crfs):
    orig = [os.path.join(cache, f"{stem}_orig_{p}.npy") for p in PLANE_NAMES]
    bases = {c: [os.path.join(cache, f"{stem}_crf{c}_{p}.npy") for p in PLANE_NAMES] for c in crfs}
    return orig, bases


def _save_stack(path, planes):
    tmp = path + ".tmp.npy"
    np.save(tmp, np.ascontiguousarray(np.stack(planes)))
    os.replace(tmp, path)


def _convert_pickle(pkl, crfs, orig_paths, base_paths):
    """Old cache (list of (orig plane, base plane, qv), ordered crf -> frame -> Y,U,V) -> new .npy files."""
    with open(pkl, "rb") as fh:
        items = pickle.load(fh)
    per_crf = len(items) // len(crfs)
    for ci, c in enumerate(crfs):
        part = items[ci * per_crf:(ci + 1) * per_crf]
        for k in range(3):
            if ci == 0:
                _save_stack(orig_paths[k], [o[..., 0] for o, _, _ in part[k::3]])
            _save_stack(base_paths[c][k], [b[..., 0] for _, b, _ in part[k::3]])
    del items


def build_video_pairs(files, size, frames_per_clip, crfs, base, cache, in_memory=False):
    """For every clip and CRF: (original plane, base plane, qv) pairs, every 3rd frame, planes Y, U, V separately.
    Arrays are opened from the cache on disk (memory-mapped) unless in_memory=True."""
    import bhv
    pairs = []
    for f in files:
        stem = _stem(f, size, frames_per_clip, base)
        orig_p, base_p = _npy_paths(cache, stem, crfs)
        need = [c for c in crfs if not all(os.path.exists(p) for p in base_p[c])]
        if need or not all(os.path.exists(p) for p in orig_p):
            old = os.path.join(cache, stem + "_" + "-".join(map(str, crfs)) + ".pkl")
            if os.path.exists(old):
                _convert_pickle(old, crfs, orig_p, base_p)
                print(f"  {os.path.basename(f)}: old cache converted to disk files (you may delete {os.path.basename(old)})", flush=True)
            else:
                frames, fps = bhv.read_video(f, size, frames_per_clip)
                h, w = frames[0][0].shape
                if not all(os.path.exists(p) for p in orig_p):
                    for k in range(3):
                        _save_stack(orig_p[k], [fo[k] for fo in frames[::3]])     # every 3rd frame is plenty
                for crf in need:
                    _, dec = bhv.std_encode(frames, w, h, fps, 1 if base == "h264" else 2, crf)
                    for k in range(3):
                        _save_stack(base_p[crf][k], [fb[k] for fb in dec[::3]])
                del frames
        mode = None if in_memory else "c"          # "c": read from disk, never written back
        O = [np.load(p, mmap_mode=mode) for p in orig_p]
        views = [[O[k][i][..., None] for i in range(O[k].shape[0])] for k in range(3)]   # shared by every CRF
        n = 0
        for crf in crfs:
            Bs = [np.load(p, mmap_mode=mode) for p in base_p[crf]]
            q = qvalue("video", crf)
            for k in range(3):
                for i in range(O[k].shape[0]):
                    pairs.append(Pair(views[k][i], Bs[k][i][..., None], q, os.path.basename(f), crf, k))
                    n += 1
        print(f"  {os.path.basename(f)}: {n} plane pairs", flush=True)
    return pairs


def build_image_pairs(files, steps, cache, max_side):
    import bhi2
    from PIL import Image
    pairs = []
    for f in files:
        if f.lower().endswith(VIDEO_EXT):
            import bhv
            frames, _ = bhv.read_video(f, None, 60)
            imgs = [bhv.yuv_to_rgb(fr) for fr in frames[::15]]
        else:
            imgs = [np.array(Image.open(f).convert("RGB"))]
        for im in imgs:
            if max(im.shape[:2]) > max_side:
                s = int(math.ceil(max(im.shape[:2]) / max_side)); im = np.ascontiguousarray(im[::s, ::s])
            for d in steps:
                p = bhi2.build_base(im, d)
                pairs.append(Pair(im, p["rec"], qvalue("image", d), os.path.basename(f), d, -1))
        print(f"  {os.path.basename(f)}: {len(imgs) * len(steps)} picture pairs", flush=True)
    return pairs


def pick_test(pairs, n, rng=None):
    """Up to n test pairs spread evenly over (clip, quality, plane) groups, frames spread inside each group."""
    groups = {}
    for p in pairs:
        groups.setdefault((getattr(p, "clip", ""), getattr(p, "crf", 0), getattr(p, "plane", 0)), []).append(p)
    keys = sorted(groups)
    if not keys:
        return []
    per = max(1, n // len(keys))
    out = []
    for k in keys:
        g = groups[k]
        idx = np.unique(np.linspace(0, len(g) - 1, min(per, len(g))).round().astype(int))
        out += [g[i] for i in idx]
    if len(out) > n:            # more groups than n: keep an even spread of groups
        out = [out[i] for i in np.unique(np.linspace(0, len(out) - 1, n).round().astype(int))]
    return out


def test_table(test, gains):
    """Lines of text: teacher gain per base quality (and per plane kind for video)."""
    rows = {}
    for p, g in zip(test, gains):
        crf, plane = getattr(p, "crf", 0), getattr(p, "plane", 0)
        rows.setdefault(("all", "all"), []).append(g)
        rows.setdefault((crf, "all"), []).append(g)
        if plane >= 0:
            rows.setdefault(("all", "Y" if plane == 0 else "U/V"), []).append(g)
    lines = [f"  {'quality':>10} {'planes':>6} {'count':>5} {'average':>8} {'min':>7} {'max':>7}"]
    for (crf, pl) in sorted(rows, key=lambda t: (t[0] != "all", str(t[0]).zfill(5), t[1] != "all", t[1])):
        g = rows[(crf, pl)]
        name = "every" if crf == "all" else (f"CRF {crf}" if isinstance(crf, int) else f"step {crf:g}")
        lines.append(f"  {name:>10} {pl:>6} {len(g):5d} {np.mean(g):+8.2f} {np.min(g):+7.2f} {np.max(g):+7.2f}")
    clips = sorted({getattr(p, "clip", "") for p in test})
    lines.append(f"  test material: {len(clips)} clip(s)/picture(s): " + ", ".join(clips[:8]) + (" ..." if len(clips) > 8 else ""))
    return lines
