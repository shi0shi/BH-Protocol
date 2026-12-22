#!/usr/bin/env python3
"""bh_teacher_train.py - train the BH teacher on the RTX 3090 (PyTorch). Shio's main video goal, Oct 21, 2026.

WHAT IT LEARNS
  The teacher looks at the BASE picture (H.264/AV1 frame for .bhv, wavelet picture for .bhi) and guesses the
  original: less blockiness, less blur, less ringing. Then BH's fix-up layer still checks every pixel against the
  promise X, so the teacher can only help: it can never make a pixel more than X wrong.
  Better teacher = better average picture AND fewer fix-ups (smaller file).

TWO KINDS
  --kind video   one plane in, one plane out (used on Y, U and V). Base = x264 (or --base av1) at several CRFs.
                 Data: your own video clips (mp4/mov/mkv) in --data.
  --kind image   RGB in, RGB out. Base = BH wavelet at several steps. Data: pictures (png/jpg) or clips in --data.

HOW IT KEEPS ENCODER AND DECODER IDENTICAL
  Training ends with "quantization-aware" steps: the net is trained while every weight is rounded to a whole
  number (-127..127, power-of-two scale) and every activation to a whole number (0..255), exactly like the
  integer maths in bh_teacher_np.py. The exported .bhm then gives the same pixels on every machine.

SET-UP ON WINDOWS (once)
  1. Python 3.10+ from python.org (tick "Add to PATH")
  2. pip install numpy pillow
     pip install torch --index-url https://download.pytorch.org/whl/cu121
  3. ffmpeg: winget install -e --id Gyan.FFmpeg        (needed for video)
  4. gcc (for the BH C core):  winget install -e --id BrechtSanders.WinLibs.POSIX.UCRT
  5. Check: python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
     should print: True NVIDIA GeForce RTX 3090

RUN (examples)
  python bh_teacher_train.py --kind video --data D:\\clips --out models\\video_teacher.bhm
  python bh_teacher_train.py --kind video --data D:\\clips --size 1280x720 --steps 40000 --width 48 --depth 8
  python bh_teacher_train.py --kind image --data D:\\photos --out models\\image_teacher.bhm
  python bh_teacher_train.py --kind video --data D:\\clips --test D:\\test_clips --eval-codec --x 12
Put a few clips you did NOT train on in --test (or the script holds back 10% of frames) so the scores are honest.
The finished model goes in the models folder next to bhi2.py / bhv.py; encode with --teacher models\\<name>.bhm.

Defaults (about 20-40 minutes on a 3090): 20,000 steps, batch 32 patches of 96x96, width 32, depth 6.
"""
import argparse
import glob
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bh_teacher_np as TNP   # noqa: E402  (file format + exact integer inference)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("PyTorch is not installed. See the set-up steps at the top of this file.")
    sys.exit(1)

MAX_WIDTH = 48          # 9 * 48 * 127 * 255 < 2^24: sums stay exact even in float32
from bh_teacher_data import (VIDEO_EXT, IMAGE_EXT, qvalue, list_files, build_video_pairs, build_image_pairs,  # noqa: E402
                             pick_test, test_table)
import bh_teacher_eval as TEV   # noqa: E402  (honest test table + codec check, no PyTorch needed)


class PatchSampler:
    """Keeps every (original, base) pair on the GPU and cuts random patches from them."""

    def __init__(self, pairs, patch, device, where="auto"):
        self.items = []
        uniq = {}
        for o, b, _ in pairs:                   # originals are shared by every base quality: count/copy them once
            uniq.setdefault(id(o), o); uniq.setdefault(id(b), b)
        total = sum(v.size for v in uniq.values())
        # where: auto = on the GPU if small (< 6 GB) else left on disk; disk = read from the cache on disk (SSD);
        #        ram = loaded into normal memory; vram = copied onto the GPU (needs the room)
        if where == "auto":
            store = device if total < 6e9 else torch.device("cpu")
        elif where == "vram":
            store = device
        else:
            store = torch.device("cpu")
        self.total_gb, self.store = total / 1e9, store
        if where == "vram" and total > 20e9:
            print(f"  WARNING: {total / 1e9:.1f} GB of pictures may not fit in the GPU memory (a 3090 has 24 GB)")
        if store != device:
            how = "loaded into normal memory (RAM)" if where == "ram" else "read from the cache on disk (SSD)"
            print(f"  {total / 1e9:.1f} GB of training pictures: {how}, patches go to the GPU")
        else:
            print(f"  {total / 1e9:.1f} GB of training pictures: copied onto the GPU")
        tens = {}

        def T(a):
            if id(a) not in tens:
                tens[id(a)] = torch.from_numpy(np.ascontiguousarray(a)).to(store)
            return tens[id(a)]
        for o, b, q in pairs:
            if o.shape[0] < patch or o.shape[1] < patch:
                continue
            self.items.append((T(o), T(b), q))
        if not self.items:
            raise SystemExit("no training pictures big enough for the patch size")
        self.patch, self.device = patch, device
        self.weights = np.array([o.shape[0] * o.shape[1] for o, _, _ in self.items], float)
        self.weights /= self.weights.sum()

    def batch(self, n, rng):
        P = self.patch; xs, ys = [], []
        for i in rng.choice(len(self.items), n, p=self.weights):
            o, b, q = self.items[i]
            y0 = rng.integers(0, o.shape[0] - P + 1); x0 = rng.integers(0, o.shape[1] - P + 1)
            oc = o[y0:y0 + P, x0:x0 + P].to(self.device).float(); bc = b[y0:y0 + P, x0:x0 + P].to(self.device).float()
            if rng.random() < 0.5:
                oc, bc = oc.flip(1), bc.flip(1)
            qc = torch.full((P, P, 1), (q - 128) / 64.0, device=self.device)
            xs.append(torch.cat([(bc - 128) / 64.0, qc], 2)); ys.append((oc - bc) / 64.0)
        x = torch.stack(xs).permute(0, 3, 1, 2).contiguous(); y = torch.stack(ys).permute(0, 3, 1, 2).contiguous()
        return x, y


def peak_ram_gb():
    """Highest memory this program has used (GB). Memory-mapped files count too, so 'disk' mode can look big here."""
    try:
        import resource                                   # Linux / Mac
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1024 ** 2 if sys.platform.startswith("linux") else 1024 ** 3)
    except ImportError:
        pass
    try:
        import psutil                                     # Windows: pip install psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 1024 ** 3
    except Exception:
        return float("nan")


# ============================================================================ model
def round_ste(x):
    return x + (torch.floor(x + 0.5) - x).detach()      # round half up, like the integer decoder


class Teacher(nn.Module):
    def __init__(self, planes, width, depth):
        super().__init__()
        dims = [planes + 1] + [width] * (depth - 1) + [planes]
        self.convs = nn.ModuleList([nn.Conv2d(dims[i], dims[i + 1], 3, padding=0) for i in range(depth)])
        nn.init.zeros_(self.convs[-1].weight); nn.init.zeros_(self.convs[-1].bias)   # start as "change nothing"
        self.qat = False
        self.register_buffer("fa", torch.full((depth + 1,), float(TNP.IN_SHIFT)))     # activation scales (log2)
        self.fa[-1] = TNP.OUT_SHIFT

    @staticmethod
    def weight_shift(w):
        m = float(w.detach().abs().max().clamp_min(1e-6))
        return min(14, int(math.floor(math.log2(127.0 / m))))

    def forward(self, x, record=None):
        n = len(self.convs)
        for i, c in enumerate(self.convs):
            xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
            if self.qat:
                fw = self.weight_shift(c.weight); fin = float(self.fa[i]); fout = float(self.fa[i + 1])
                wq = torch.clamp(round_ste(c.weight * 2 ** fw), -127, 127) / 2 ** fw
                bq = round_ste(c.bias * 2 ** (fw + fin)) / 2 ** (fw + fin)
                x = F.conv2d(xp, wq, bq)
                if i < n - 1:
                    x = torch.clamp(x, 0, 255 / 2 ** fout)
                    x = round_ste(x * 2 ** fout) / 2 ** fout
                else:
                    x = torch.clamp(round_ste(x * 2 ** fout) / 2 ** fout, -255 / 64, 255 / 64)
            else:
                x = c(xp)
                if i < n - 1:
                    x = F.relu(x)
                    if record is not None:
                        record.append(x.detach())
        return x

    @torch.no_grad()
    def calibrate(self, sampler, rng, batches=20):
        """Pick each hidden layer's activation scale (power of two) so 99.99% of values fit in 0..255."""
        acts = [[] for _ in range(len(self.convs) - 1)]
        for _ in range(batches):
            x, _ = sampler.batch(16, rng); rec = []
            self.forward(x, rec)
            for i, a in enumerate(rec):
                acts[i].append(a.flatten()[::97].float().cpu())
        for i, a in enumerate(acts):
            hi = float(torch.quantile(torch.cat(a), 0.9999).clamp_min(1e-3))
            self.fa[i + 1] = float(max(0, min(12, math.floor(math.log2(255.0 / hi)))))

    def export(self):
        """Integer layers for the .bhm file (same rounding as the QAT forward pass)."""
        layers, n = [], len(self.convs)
        fa = [int(v) for v in self.fa.tolist()]
        for i, c in enumerate(self.convs):
            W = c.weight.detach().cpu().double().numpy(); b = c.bias.detach().cpu().double().numpy()
            fw = self.weight_shift(c.weight)
            while fw + fa[i] - fa[i + 1] < 1 and i + 1 < n:
                fa[i + 1] -= 1          # coarser activations for this layer (rare); the next layer reads the same scale
            sh = fw + fa[i] - fa[i + 1]
            if sh < 1:
                raise RuntimeError(f"layer {i}: shift {sh} < 1 (output layer weights too large)")
            Wq = np.clip(np.floor(W * 2 ** fw + 0.5), -127, 127).astype(np.int8)          # [cout, cin, 3, 3]
            bq = np.floor(b * 2 ** (fw + fa[i]) + 0.5).astype(np.int64)
            layers.append(dict(W=np.ascontiguousarray(Wq.transpose(0, 2, 3, 1)), b=bq, shift=sh, relu=i < n - 1))
        return layers

    def fix_shifts(self):
        """Make sure every layer's shift is at least 1 (lower an activation scale if needed)."""
        for i, c in enumerate(self.convs):
            fw = self.weight_shift(c.weight)
            while fw + float(self.fa[i]) - float(self.fa[i + 1]) < 1 and i + 1 < len(self.convs):
                self.fa[i + 1] -= 1


# ============================================================================ exact integer inference on the GPU
@torch.no_grad()
def int_apply_gpu(net, img, qv, device):
    """Same maths as bh_teacher_np.IntNet.apply, on the GPU (sums of whole numbers below 2^24 are exact in float32)."""
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    im = img[..., None] if img.ndim == 2 else img
    H, W, C = im.shape
    x = torch.from_numpy(im.astype(np.float32) - 128).to(device).permute(2, 0, 1)[None]
    if net.qchan:
        x = torch.cat([x, torch.full((1, 1, H, W), float(qv - 128), device=device)], 1)
    for L in net.layers:
        Wt = torch.from_numpy(L["W"].astype(np.float32)).to(device).permute(0, 3, 1, 2)   # cout, cin, 3, 3
        cols = F.unfold(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3)                        # 1, cin*9, H*W
        acc = (Wt.reshape(Wt.shape[0], -1) @ cols[0]).reshape(1, -1, H, W) + torch.from_numpy(L["b"].astype(np.float32)).to(device)[None, :, None, None]
        v = torch.floor((acc + 2 ** (L["shift"] - 1)) / 2 ** L["shift"])
        x = torch.clamp(v, 0, 255) if L["relu"] else torch.clamp(v, -255, 255)
    out = np.clip(im.astype(np.int32) + x[0].permute(1, 2, 0).round().cpu().numpy().astype(np.int32), 0, 255).astype(np.uint8)
    return out[..., 0] if img.ndim == 2 else out


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b) ** 2)
    return 99.0 if m == 0 else 10 * math.log10(255 * 255 / m)


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["video", "image"], default="video")
    ap.add_argument("--data", required=True, help="folder with your training clips / pictures")
    ap.add_argument("--test", help="folder with clips / pictures NOT used for training (else 10%% held back)")
    ap.add_argument("--out", default=os.path.join(HERE, "models", "teacher.bhm"))
    ap.add_argument("--base", choices=["h264", "av1"], default="h264", help="video: which base codec")
    ap.add_argument("--size", default="640x360", help="video: frame size used for training (match your .bhv --size)")
    ap.add_argument("--frames", type=int, default=150, help="video: frames read per clip")
    ap.add_argument("--crfs", default="18,23,28,33", help="video: base qualities to learn")
    ap.add_argument("--steps-img", default="6,8,11,16,22,32", help="image: wavelet base steps to learn")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--qat-frac", type=float, default=0.2, help="last part of training done with integer rounding")
    ap.add_argument("--eval-codec", action="store_true", help="also encode test material with and without the teacher")
    ap.add_argument("--x", type=int, default=12, help="promise used for --eval-codec")
    ap.add_argument("--test-count", type=int, default=144, help="held-back pictures/planes scored (spread over every test clip and quality)")
    ap.add_argument("--eval-clips", type=int, default=5, help="--eval-codec: how many test clips to encode (each with and without)")
    ap.add_argument("--where", choices=["auto", "disk", "ram", "vram"], default="auto",
                    help="video: where the training pictures live while training. auto = as before (GPU if under 6 GB, else "
                         "read from the SSD cache). disk = always read from the SSD cache. ram = load all into normal memory. "
                         "vram = copy all onto the GPU. Compare them with the 'RUN SUMMARY' printed at the end.")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.width > MAX_WIDTH:
        sys.exit(f"--width must be at most {MAX_WIDTH} (exact maths limit)")
    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "  (no GPU found: this will be slow)"))
    rng = np.random.default_rng(0); torch.manual_seed(0)
    cache = os.path.join(HERE, "teacher_cache"); os.makedirs(cache, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    exts = VIDEO_EXT if a.kind == "video" else IMAGE_EXT + VIDEO_EXT
    files = list_files(a.data, exts)
    tfiles = list_files(a.test, exts) if a.test else []
    if not files:
        sys.exit(f"no {'clips' if a.kind == 'video' else 'pictures'} found in {a.data}")
    print(f"building training pairs from {len(files)} files (cached in {cache}) ...", flush=True)
    t0 = time.time()
    if a.kind == "video":
        size = tuple(int(v) for v in a.size.lower().split("x"))
        crfs = [int(v) for v in a.crfs.split(",")]
        pairs = build_video_pairs(files, size, a.frames, crfs, a.base, cache, a.where == "ram")
        test_pairs = build_video_pairs(tfiles, size, a.frames, crfs, a.base, cache, False) if tfiles else []
        planes = 1
    else:
        steps = [float(v) for v in a.steps_img.split(",")]
        pairs = build_image_pairs(files, steps, cache, 1600)
        test_pairs = build_image_pairs(tfiles, steps, cache, 1600) if tfiles else []
        planes = 3
    if not test_pairs:
        idx = rng.permutation(len(pairs)); k = max(1, len(pairs) // 10)
        test_pairs = [pairs[i] for i in idx[:k]]; pairs = [pairs[i] for i in idx[k:]]
    t_load = time.time() - t0
    print(f"  {len(pairs)} training pairs, {len(test_pairs)} test pairs ({t_load:.0f}s)", flush=True)

    t1 = time.time()
    sampler = PatchSampler(pairs, a.patch, dev, a.where)
    t_place = time.time() - t1
    net = Teacher(planes, a.width, a.depth).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    qat_start = int(a.steps * (1 - a.qat_frac))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.time(); run = 0.0; base_run = 0.0; t_data = 0.0
    for step in range(a.steps):
        if step == qat_start:
            net.calibrate(sampler, rng); net.fix_shifts(); net.qat = True
            print(f"  step {step}: switching to integer-rounded training; activation scales {net.fa.tolist()}", flush=True)
        tb = time.time()
        x, y = sampler.batch(a.batch, rng)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_data += time.time() - tb
        out = net(x)
        loss = F.mse_loss(out, y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * float(loss); base_run = 0.98 * base_run + 0.02 * float((y ** 2).mean())
        if step % 500 == 0 or step == a.steps - 1:
            gain = 10 * math.log10(max(base_run, 1e-12) / max(run, 1e-12))
            print(f"  step {step:6d}  error {run * 4096:7.2f} (doing nothing: {base_run * 4096:7.2f}) = {gain:+.2f} dB  "
                  f"{time.time() - t0:5.0f}s", flush=True)
    t_train = time.time() - t0
    vram = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")
    summary = (f"{time.strftime('%Y-%m-%d %H:%M')}  where={a.where} (stored on {sampler.store.type})  data={sampler.total_gb:.1f} GB  "
               f"steps={a.steps} batch={a.batch} patch={a.patch} width={a.width} depth={a.depth}  "
               f"loading {t_load:.0f}s + placing {t_place:.0f}s  training {t_train:.0f}s = {1000 * t_train / a.steps:.1f} s per 1000 steps  "
               f"(cutting patches: {100 * t_data / max(t_train, 1e-9):.0f}% of that)  "
               f"peak RAM {peak_ram_gb():.1f} GB  peak GPU memory {vram:.1f} GB  final gain {gain:+.2f} dB")
    print("\nRUN SUMMARY (write this down or send the file bh_teacher_runlog.txt):\n  " + summary, flush=True)
    try:
        with open(os.path.join(HERE, "bh_teacher_runlog.txt"), "a") as fh:
            fh.write(summary + "\n")
    except OSError:
        pass

    # ---- export + exact check
    layers = net.export()
    info = (f"BH teacher, kind={a.kind}, base={'wavelet' if a.kind == 'image' else a.base}, width={a.width}, "
            f"depth={a.depth}, steps={a.steps}, trained on {len(files)} files from {a.data}, "
            f"{time.strftime('%Y-%m-%d %H:%M')}")
    mid = TNP.save_bhm(a.out, layers, planes, 1, 0 if a.kind == "image" else (1 if a.base == "h264" else 2), info)
    net_int = TNP.load_bhm(a.out)
    print(f"saved {a.out}  (model id {mid[:16]}...)")
    # exact integer check + honest scores on held-back material, spread over every test clip, quality and plane
    # (Oct 22 fix: before, only the first 40 planes were scored = first test clip at its best quality).
    # Same code as bh_teacher_eval.py, which can re-score a saved model later without training again.
    fast = (lambda n, im, q: int_apply_gpu(n, im, q, dev)) if dev.type == "cuda" else None
    test, gains, checked, differ = TEV.score(net_int, test_pairs, a.test_count, planes, fast)
    TEV.report(test, gains, checked, differ)
    if a.eval_codec and tfiles:
        size = tuple(int(v) for v in a.size.lower().split("x"))
        TEV.eval_codec_all(a.kind, tfiles, a.out, a.x, size, a.base, a.eval_clips)


if __name__ == "__main__":
    import bh_logtee
    bh_logtee.start("bh_teacher_train")
    main()
