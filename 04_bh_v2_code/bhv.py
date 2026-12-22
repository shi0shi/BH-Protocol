#!/usr/bin/env python3
"""bhv.py - BH Video (.bhv) version 1: a real video file with the BH promise (Oct 21, 2026).

Colour: Y, U, V planes (4:2:0, the format phones record in). Promise: every Y, U and V sample of every frame
within X of the original (X = 0: exact). Two kinds of base, chosen per file:
  NATIVE  (base 0): keyframes = BH wavelet picture + fix-ups (the CORE); other frames = last frame moved by
          motion vectors (16x16 blocks, half-pixel) + fix-ups (the CHANGES). 8x8 blocks still within X cost one
          flag and nothing else (DARK MATTER: the old pixels are still true).
  WRAPPED (base 1 = H.264, 2 = AV1): a normal video stream is the base (great average quality), optionally cleaned
          by the TEACHER, and BH's fix-up layer patches only the samples that break the promise. H.264 and AV1
          decoding is bit-exact by their standards, so the fix-ups land on exactly the right values.
Fix-ups know where last frame needed fixes (they tend to come back in the same places).

USE
  python bhv.py encode clip.mp4 clip.bhv --x 12                    native BH, promise 12
  python bhv.py encode clip.mp4 clip.bhv --x 12 --base h264        H.264 base + BH promise (needs ffmpeg)
  python bhv.py encode clip.mp4 clip.bhv --x 12 --base h264 --teacher models/video_teacher.bhm
  python bhv.py decode clip.bhv out.mp4        (or out_%04d.png)    python bhv.py info clip.bhv
Options: --size 640x360 (scale first; default keeps the clip's size), --frames 120, --crf 23 (wrapped base quality),
         --keyint 30 (native: a keyframe every N frames), --no-residual (native: change frames without the wavelet change)

FILE LAYOUT (big-endian), signature 89 42 48 56 0D 0A 1A 0A, chunks [len u32][type][data][CRC-32]:
  HEAD  w u32, h u32, frames u32, fps_num u16, fps_den u16, colour u8 (1 = YUV 4:2:0), X u8, base u8,
        extras u8 (bit 0 teacher), keyint u16, crf u8 (wrapped base quality, also the teacher's quality input)
  Every keyint frames the fix-up layer forgets last frame (a fresh core), so one lost frame can't break the rest.
  PROM  the promise in words           TCHR  teacher model SHA-256 + name (declared library link)
  BASE  (wrapped only) the H.264 / AV1 stream (piece index u16 + bytes; pieces of up to 1 MB)
  FRAM  one per frame: index u32, kind u8 (0 key, 1 change), [native change: motion vectors], then for Y, U, V:
        flags u16, nbytes u32, fix-up bytes; [native key: per plane wavelet step u16 + nbytes u32 + bytes first]
  FRM2  (Oct 21 evening, native only) a change frame that also carries a small wavelet picture of what changed:
        index u32, kind u8 (= 2), motion vectors, then for Y, U, V: nbytes u32 + 16 steps (u16) + the coded change
        (stored as change/2 + 128), then flags u16, nbytes u32, fix-ups. Used only on frames where it pays.
        Older readers don't know FRM2, so to them that frame is missing (grey), never misread.
  META, END
A damaged FRAM greys that frame and every change frame after it until the next keyframe (declared links, the
BH Atom chain rule). A damaged BASE/HEAD: the file is refused (never wrong).
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhcore as B   # noqa: E402
import bhi2          # noqa: E402

SIG = b"\x89BHV\r\n\x1a\n"
BS = 16
_chunk = bhi2._chunk


# ------------------------------------------------------------------ YUV helpers
def read_video(path, size=None, frames=None):
    """Returns list of (Y, U, V) uint8 planes using ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is needed to read video files")
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height,r_frame_rate", "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    # some files make ffprobe print more than one line (two "first" video streams): use the first line that has 3 fields
    line = next((ln for ln in probe.stdout.splitlines() if len(ln.strip().split(",")) >= 3), "")
    w0, h0, fr = (line.strip().split(",") + ["", "", ""])[:3]
    w, h = (int(w0), int(h0)) if size is None else size
    try:
        num, den = (int(x) for x in fr.strip().split("/"))
        if num <= 0 or den <= 0:
            raise ValueError
    except ValueError:
        num, den = 30, 1              # frame rate missing or 0/0: only used for bit-rate numbers, never for the pictures
    cmd = ["ffmpeg", "-v", "error", "-i", path]
    if size is not None:
        cmd += ["-vf", f"scale={w}:{h}:flags=area"]
    if frames:
        cmd += ["-frames:v", str(frames)]
    cmd += ["-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return split_yuv(raw, w, h), (num, den)


def split_yuv(raw, w, h):
    fs = w * h * 3 // 2; out = []
    for i in range(len(raw) // fs):
        f = np.frombuffer(raw, np.uint8, fs, i * fs)
        Y = f[:w * h].reshape(h, w); U = f[w * h:w * h + w * h // 4].reshape(h // 2, w // 2)
        V = f[w * h + w * h // 4:].reshape(h // 2, w // 2)
        out.append((Y.copy(), U.copy(), V.copy()))
    return out


def join_yuv(frames):
    return b"".join(p.tobytes() for f in frames for p in f)


def write_video(frames, w, h, fps, path):
    if path.lower().endswith(".png") or "%" in path:
        from PIL import Image
        for i, f in enumerate(frames):
            Image.fromarray(yuv_to_rgb(f)).save(path % i if "%" in path else path)
        return
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
                    "-r", f"{fps[0]}/{fps[1]}", "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", path],
                   input=join_yuv(frames), check=True)


def yuv_to_rgb(f):
    """BT.601 limited range, integer (only for looking at frames; the promise is on Y, U, V)."""
    Y, U, V = (p.astype(np.int32) for p in f)
    U = np.repeat(np.repeat(U, 2, 0), 2, 1)[:Y.shape[0], :Y.shape[1]] - 128
    V = np.repeat(np.repeat(V, 2, 0), 2, 1)[:Y.shape[0], :Y.shape[1]] - 128
    C = (Y - 16) * 298
    r = (C + 409 * V + 128) >> 8; g = (C - 100 * U - 208 * V + 128) >> 8; b = (C + 516 * U + 128) >> 8
    return np.clip(np.stack([r, g, b], 2), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ standard-codec base (wrapped)
def std_encode(frames, w, h, fps, kind, crf, preset=None):
    """Encode with x264 (kind 1) or SVT-AV1 (kind 2); returns (stream bytes, decoded frames)."""
    tmp = tempfile.mkdtemp()
    try:
        ext = ".264" if kind == 1 else ".ivf"
        out = os.path.join(tmp, "base" + ext)
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
               "-r", f"{fps[0]}/{fps[1]}", "-i", "-"]
        if kind == 1:
            cmd += ["-c:v", "libx264", "-preset", preset or "slow", "-crf", str(crf), "-pix_fmt", "yuv420p", "-bsf:v", "h264_mp4toannexb", out]
        else:
            cmd += ["-c:v", "libsvtav1", "-preset", str(preset or 6), "-crf", str(crf), "-pix_fmt", "yuv420p", out]
        r = subprocess.run(cmd, input=join_yuv(frames), capture_output=True)
        if r.returncode:
            raise RuntimeError("ffmpeg failed: " + r.stderr.decode(errors="replace")[-1500:])
        data = open(out, "rb").read()
        return data, std_decode(data, w, h, kind)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def std_decode(data, w, h, kind):
    tmp = tempfile.mkdtemp()
    try:
        p = os.path.join(tmp, "base" + (".264" if kind == 1 else ".ivf"))
        open(p, "wb").write(data)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                             capture_output=True, check=True).stdout
        return split_yuv(raw, w, h)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ frame coding
def _fix(plane, X, base, hint):
    """Fix-up one plane; try with/without guessing the base's error from neighbours, keep the smaller."""
    best = None
    for f in (B.F_BLOCKSKIP, B.F_BLOCKSKIP | B.F_SPATIAL):
        st, rec = B.pixel_encode(plane, X, f, base=base, hint=hint)
        if best is None or len(st[0]) < len(best[1]):
            best = (f, st[0], rec)
    return best


def _plane_hint(prev_rec, prev_base):
    """Where last frame needed fixes (1) or not (0)."""
    if prev_rec is None or prev_base is None:
        return None
    return (prev_rec != prev_base).astype(np.uint8)


def mc_planes(prev, mv, w, h):
    Y = B.motion_copy(prev[0], mv, BS)
    mvc = (mv + 1) >> 1                         # chroma: half the luma vector (in chroma half-pixels)
    U = B.motion_copy(prev[1], mvc, BS // 2); V = B.motion_copy(prev[2], mvc, BS // 2)
    return (Y, U, V)


def key_step(X):
    return max(1.0, 0.75 * X) if X else 0      # same 'best picture' rule as .bhi v2


def _worth(frames_k, recs, nbytes):
    """bytes discounted by quality (same 'picture for its size' score as .bhi v2): lower is better."""
    m = np.mean([np.mean((f.astype(np.float64) - r) ** 2) for f, r in zip(frames_k, recs)])
    return nbytes / 1.2 ** (10 * np.log10(255 * 255 / max(m, 1e-9)))


def encode(frames, fps, X, base_kind=0, crf=23, keyint=30, teacher=None, preset=None, meta=None, verbose=False,
           teacher_check=True, residual=1.7):
    """With a teacher, the video is also made without it; the teacher is used only if the file gets smaller, or at
    most 2% bigger with at least +0.1 dB on Y (a library link is used only when it pays)."""
    out = _encode(frames, fps, X, base_kind, crf, keyint, teacher, preset, meta, verbose, residual)
    if teacher is None or not teacher_check or not base_kind:
        return out
    alt = _encode(frames, fps, X, base_kind, crf, keyint, None, preset, meta, verbose, residual)
    def q(recs):
        m = np.mean([np.mean((f[0].astype(np.float64) - r[0]) ** 2) for f, r in zip(frames, recs)])
        return 10 * np.log10(255 * 255 / max(m, 1e-9))
    use = len(out[0]) < len(alt[0]) or (len(out[0]) <= 1.02 * len(alt[0]) and q(out[1]) >= q(alt[1]) + 0.1)
    (out if use else alt)[2]["teacher_used"] = use
    return out if use else alt


def _encode(frames, fps, X, base_kind=0, crf=23, keyint=30, teacher=None, preset=None, meta=None, verbose=False,
            residual=1.7):
    h, w = frames[0][0].shape
    body = b""; recs = []; stats = dict(base=0, mv=0, fix=0, key=0)
    std_frames = None
    if base_kind:
        data, std_frames = std_encode(frames, w, h, fps, base_kind, crf, preset)
        for i in range(0, len(data), 1 << 20):
            body += _chunk("BASE", struct.pack(">H", i >> 20) + data[i:i + (1 << 20)])
        stats["base"] = len(data)
    prev = prev_base = None
    for fi, f in enumerate(frames):
        out = struct.pack(">I", fi)
        if base_kind:
            cur_base = std_frames[fi]
            if teacher is not None:
                cur_base = tuple(teacher.apply(p, min(255, crf * 6)) for p in cur_base)
            out += b"\x01"
            rec = []
            for k in range(3):
                hint = None if (prev is None or fi % keyint == 0) else (prev[k] != prev_base[k]).astype(np.uint8)
                fl, data, r = _fix(f[k], X, cur_base[k], hint)
                out += struct.pack(">HI", fl, len(data)) + data; rec.append(r); stats["fix"] += len(data)
            rec = tuple(rec); base_used = cur_base
        elif fi % keyint == 0:
            out += b"\x00"; rec = []; base_used = []
            for k in range(3):
                d = key_step(X) * (1.0 if k == 0 else 2.0)
                if d:
                    steps = bhi2.wavelet_steps(d)[:16]
                    wd, wrec = B.wavelet_encode(f[k], steps, 5, bhi2.THETA, bhi2.RHO)
                else:
                    steps = np.zeros(16, np.int32); wd, wrec = b"", None
                out += struct.pack(">I", len(wd)) + steps.astype(">u2").tobytes() + wd
                stats["key"] += len(wd)
                if wrec is None:
                    fl = 0; st, r = B.pixel_encode(f[k], X, 0); data = st[0]
                else:
                    fl, data, r = _fix(f[k], X, wrec, None)
                out += struct.pack(">HI", fl, len(data)) + data; stats["key"] += len(data)
                rec.append(r); base_used.append(wrec if wrec is not None else r)
            rec = tuple(rec); base_used = tuple(base_used)
        else:
            out += b"\x01"
            mv = B.motion_search(f[0], prev[0], BS, 16, 4)
            nbx = -(-w // BS)
            mvd = B.ints_encode(mv[0::2], nbx) ; mvd2 = B.ints_encode(mv[1::2], nbx)
            out += struct.pack(">II", len(mvd), len(mvd2)) + mvd + mvd2; stats["mv"] += len(mvd) + len(mvd2)
            mc = mc_planes(prev, mv, w, h)
            hints = []
            for k in range(3):
                hint = (prev[k] != prev_base[k]).astype(np.uint8) if prev_base is not None else None
                hints.append(None if (hint is not None and hint.shape != mc[k].shape) else hint)
            # option A: motion copy + fix-ups (v1)
            A = [_fix(f[k], X, mc[k], hints[k]) for k in range(3)]
            best = ("A", sum(len(a[1]) for a in A), [a[2] for a in A], mc, A, None)
            # option B (Oct 21 evening): + a small wavelet picture of the change; kept only if it pays (rule B3)
            if residual and X:          # residual = how much to favour the change picture (1.7: tuned Oct 21 on 2 clips)
                for mult in (1.0, 2.0):
                    parts, base_b = [], []
                    for k in range(3):
                        d = key_step(X) * (1.0 if k == 0 else 2.0) * mult
                        steps = bhi2.wavelet_steps(d / 2)[:16]
                        diff = f[k].astype(np.int16) - mc[k]
                        enc = np.clip((diff + 256) >> 1, 0, 255).astype(np.uint8)
                        wd, wrec = B.wavelet_encode(enc, steps, 5, bhi2.THETA, bhi2.RHO)
                        bb = np.clip(mc[k].astype(np.int16) + 2 * (wrec.astype(np.int16) - 128), 0, 255).astype(np.uint8)
                        parts.append((steps, wd)); base_b.append(bb)
                    Bf = [_fix(f[k], X, base_b[k], hints[k]) for k in range(3)]
                    nb = sum(len(p_[1]) + 36 for p_ in parts) + sum(len(b_[1]) for b_ in Bf)
                    cand = ("B", nb, [b_[2] for b_ in Bf], tuple(base_b), Bf, parts)
                    # bias > 1 favours the change picture: a better frame also helps the frames copied from it
                    if _worth(f, cand[2], cand[1]) < float(residual) * _worth(f, best[2], best[1]):
                        best = cand
            if best[0] == "A":
                for fl, data, r in A:
                    out += struct.pack(">HI", fl, len(data)) + data; stats["fix"] += len(data)
                base_used = mc
            else:
                out = out[:4] + b"\x02" + out[5:]
                for (steps, wd), (fl, data, r) in zip(best[5], best[4]):
                    out += struct.pack(">I", len(wd)) + steps.astype(">u2").tobytes() + wd
                    out += struct.pack(">HI", fl, len(data)) + data
                    stats["res"] = stats.get("res", 0) + len(wd); stats["fix"] += len(data)
                stats["res_frames"] = stats.get("res_frames", 0) + 1
                base_used = best[3]
            rec = tuple(best[2])
        body += _chunk("FRM2" if out[4] == 2 else "FRAM", out)
        prev, prev_base = rec, base_used
        recs.append(rec)
        if verbose and fi % 10 == 0:
            print(f"  frame {fi}: {len(out):,} bytes", flush=True)
    extras = 1 if teacher is not None else 0
    head = struct.pack(">IIIHHBBBBHB", w, h, len(frames), fps[0], fps[1], 1, X, base_kind, extras, keyint, crf)
    prom = "exact: every sample identical" if X == 0 else f"every Y, U and V sample within {X}/255 of the original"
    pre = _chunk("HEAD", head) + _chunk("PROM", prom.encode())
    if teacher is not None:
        pre += _chunk("TCHR", bytes.fromhex(teacher.model_id) + getattr(teacher, "name", "teacher").encode())
    if meta:
        pre += _chunk("META", "\n".join(f"{k}={v}" for k, v in meta.items()).encode())
    blob = SIG + pre + body + _chunk("END ", b"")
    stats["bytes"] = len(blob)
    return blob, recs, stats


def decode(blob, model_dirs=None):
    if blob[:8] != SIG:
        raise ValueError("not a .bhv file")
    pos = 8; chunks = []
    while pos + 12 <= len(blob):
        n, = struct.unpack(">I", blob[pos:pos + 4]); kind = blob[pos + 4:pos + 8].decode("ascii", "replace")
        if pos + 12 + n > len(blob):
            break
        data = blob[pos + 8:pos + 8 + n]; crc, = struct.unpack(">I", blob[pos + 8 + n:pos + 12 + n])
        chunks.append((kind, data, zlib.crc32(blob[pos + 4:pos + 8 + n]) & 0xFFFFFFFF == crc)); pos += 12 + n
        if kind == "END ":
            break
    hd = {}; base_parts = {}; frames = {}
    for kind, data, ok in chunks:
        if kind in ("FRAM", "FRM2"):
            if ok:
                frames[struct.unpack(">I", data[:4])[0]] = data
            continue
        if not ok:
            raise ValueError(f"chunk {kind.strip()} failed its check: refusing the file")
        if kind == "BASE":
            base_parts[struct.unpack(">H", data[:2])[0]] = data[2:]
        else:
            hd[kind] = data
    w, h, nf, fn, fd, colour, X, base_kind, extras, keyint, crf = struct.unpack(">IIIHHBBBBHB", hd["HEAD"])
    teacher = None
    if extras & 1:
        teacher = bhi2.find_model(hd["TCHR"][:32].hex(), model_dirs)
        if teacher is None:
            raise ValueError("this video needs a teacher model that isn't in the model folder: refusing")
    std_frames = None
    if base_kind:
        std_frames = std_decode(b"".join(base_parts[i] for i in sorted(base_parts)), w, h, base_kind)
    shapes = [(h, w), (h // 2, w // 2), (h // 2, w // 2)]
    out, known = [], []
    prev = prev_base = None
    for fi in range(nf):
        data = frames.get(fi)
        if data is None or (prev is None and fi % keyint != 0):   # lost, or leans on a lost frame (declared link)
            grey = tuple(np.full(s, 128, np.uint8) for s in shapes)
            out.append(grey); known.append(False); prev = None; prev_base = None
            continue
        p = 5; kind = data[4]; rec = []
        if base_kind:
            cur_base = std_frames[fi]
            if teacher is not None:
                cur_base = tuple(teacher.apply(q, min(255, crf * 6)) for q in cur_base)
            for k in range(3):
                fl, n = struct.unpack(">HI", data[p:p + 6]); p += 6
                hint = None if (prev is None or fi % keyint == 0) else (prev[k] != prev_base[k]).astype(np.uint8)
                r, _ = B.pixel_decode([data[p:p + n]], shapes[k], X, fl, base=cur_base[k], hint=hint); p += n
                rec.append(r)
            base_used = cur_base
        elif kind == 0:
            base_used = []
            for k in range(3):
                nw, = struct.unpack(">I", data[p:p + 4]); p += 4
                steps = np.frombuffer(data[p:p + 32], ">u2").astype(np.int32); p += 32
                wrec = B.wavelet_decode(data[p:p + nw], shapes[k], steps, 5, bhi2.RHO) if nw else None; p += nw
                fl, n = struct.unpack(">HI", data[p:p + 6]); p += 6
                r, _ = B.pixel_decode([data[p:p + n]], shapes[k], X, fl, base=wrec); p += n
                rec.append(r); base_used.append(wrec if wrec is not None else r)
        else:
            n1, n2 = struct.unpack(">II", data[p:p + 8]); p += 8
            nbx = -(-w // BS); nby = -(-h // BS)
            mv = np.zeros(2 * nbx * nby, np.int32)
            mv[0::2] = B.ints_decode(data[p:p + n1], nbx * nby, nbx); p += n1
            mv[1::2] = B.ints_decode(data[p:p + n2], nbx * nby, nbx); p += n2
            base_used = list(mc_planes(prev, mv, w, h))
            for k in range(3):
                if kind == 2:       # a small wavelet picture of the change, added to the motion copy first
                    nw, = struct.unpack(">I", data[p:p + 4]); p += 4
                    steps = np.frombuffer(data[p:p + 32], ">u2").astype(np.int32); p += 32
                    wrec = B.wavelet_decode(data[p:p + nw], shapes[k], steps, 5, bhi2.RHO); p += nw
                    base_used[k] = np.clip(base_used[k].astype(np.int16) + 2 * (wrec.astype(np.int16) - 128), 0, 255).astype(np.uint8)
                fl, n = struct.unpack(">HI", data[p:p + 6]); p += 6
                hint = (prev[k] != prev_base[k]).astype(np.uint8) if prev_base is not None else None
                r, _ = B.pixel_decode([data[p:p + n]], shapes[k], X, fl, base=base_used[k], hint=hint); p += n
                rec.append(r)
        rec = tuple(rec)
        out.append(rec); known.append(True)
        prev, prev_base = rec, tuple(base_used)
    info = dict(width=w, height=h, frames=nf, fps=(fn, fd), X=X, base=["native", "H.264", "AV1"][base_kind],
                teacher=bool(extras & 1), promise=hd.get("PROM", b"").decode(), lost_frames=[i for i, k in enumerate(known) if not k])
    return out, known, info


def main(argv):
    if len(argv) < 2 or argv[0] not in ("encode", "decode", "info"):
        print(__doc__); return 1
    def opt(name, default=None, cast=str):
        return cast(argv[argv.index(name) + 1]) if name in argv else default
    if argv[0] == "encode":
        size = tuple(int(v) for v in opt("--size").split("x")) if "--size" in argv else None
        frames, fps = read_video(argv[1], size, opt("--frames", None, int))
        kind = {"native": 0, "h264": 1, "av1": 2}[opt("--base", "native")]
        teacher = None
        if "--teacher" in argv:
            import bh_teacher_np as T
            teacher = T.load_bhm(opt("--teacher")); teacher.name = os.path.basename(opt("--teacher"))
        crf = opt("--crf", 23, int)
        blob, recs, st = encode(frames, fps, opt("--x", 0, int), kind, crf, opt("--keyint", 30, int), teacher,
                                meta={"source": os.path.basename(argv[1]), "crf": crf}, verbose="-v" in argv,
                                residual=0 if "--no-residual" in argv else 1.7)
        open(argv[2], "wb").write(blob)
        secs = len(frames) * fps[1] / fps[0]
        print(f"{argv[2]}: {len(blob):,} bytes = {8 * len(blob) / secs / 1000:,.0f} kbit/s "
              f"({len(frames)} frames {frames[0][0].shape[1]}x{frames[0][0].shape[0]})")
    else:
        blob = open(argv[1], "rb").read()
        frames, known, info = decode(blob, [opt("--models")] if "--models" in argv else None)
        if argv[0] == "decode":
            write_video(frames, info["width"], info["height"], info["fps"], argv[2])
            print(f"{argv[2]}: {info['frames']} frames; {info['promise']}" +
                  (f"; LOST frames {info['lost_frames']} (grey)" if info["lost_frames"] else ""))
        else:
            for k, v in info.items():
                print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
