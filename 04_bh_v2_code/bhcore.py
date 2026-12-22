"""bhcore.py - Python side of the BH core v2 C library (bhcore.c). Builds the library on first use (needs gcc).

Everything that decides pixels is integer-only, so encoder, decoder, other computers and the JavaScript viewer
all rebuild exactly the same picture.
"""
import ctypes
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(HERE, "bhcore.c")
_LIB = os.path.join(HERE, "libbhcore.dll" if sys.platform == "win32" else "libbhcore.so")

F_BOND, F_SPATIAL, F_BLOCKSKIP, F_CARRY_STATE, F_CARRY_ROW, F_HIDDEN, F_NOBLEND, F_NOBIAS = 1, 2, 4, 8, 16, 32, 64, 128
F_MATCH, F_MATCH0, F_MATCHPX = 256, 512, 1024   # Oct 22: match memory (screens: repeated letters), used only when it pays

_lib = None
P = ctypes.c_void_p


def lib():
    global _lib
    if _lib is not None:
        return _lib
    if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
        cc = os.environ.get("CC", "gcc")
        try:
            subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", _LIB, _SRC], check=True)
        except (OSError, subprocess.CalledProcessError) as e:
            raise RuntimeError("Could not build the BH C core. Install gcc (on Windows: 'winget install -e --id "
                               "BrechtSanders.WinLibs.POSIX.UCRT' or MSYS2), then run again.") from e
    L = ctypes.CDLL(_LIB)
    L.bhp_encode.restype = ctypes.c_size_t
    L.bhp_encode.argtypes = [P, P, P, P, P, P, ctypes.c_size_t, P, P]
    L.bhp_decode.restype = ctypes.c_int
    L.bhp_decode.argtypes = [P, P, P, P, P, P, P, P, P]
    L.bhp_final_odds.restype = ctypes.c_int
    L.bhp_final_odds.argtypes = [P, P, P, P]
    L.bhp_model_size.restype = ctypes.c_int
    L.bhw_encode.restype = ctypes.c_size_t
    L.bhw_encode.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, ctypes.c_int, ctypes.c_int,
                             P, ctypes.c_size_t, P]
    L.bhw_decode.restype = ctypes.c_int
    L.bhw_decode.argtypes = [P, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, ctypes.c_int, P]
    L.bhw_dwt.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    L.bhw_encode_split.restype = ctypes.c_size_t
    L.bhw_encode_split.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, ctypes.c_int,
                                   ctypes.c_int, P, ctypes.c_size_t, P, P]
    L.bhw_decode_split.restype = ctypes.c_int
    L.bhw_decode_split.argtypes = [P, P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, P,
                                   ctypes.c_int, P]
    L.bhint_encode.restype = ctypes.c_size_t
    L.bhint_encode.argtypes = [P, ctypes.c_int, ctypes.c_int, P, ctypes.c_size_t]
    L.bhint_decode.argtypes = [P, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, P]
    L.bh_mc.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, P]
    L.bh_me.argtypes = [P, P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, P]
    _lib = L
    return L


def _ptr(a):
    return None if a is None else a.ctypes.data


def _u8(a):
    return None if a is None else np.ascontiguousarray(a, dtype=np.uint8)


def shape3(px):
    h, w = px.shape[:2]
    return h, w, (1 if px.ndim == 2 else px.shape[2])


# ------------------------------------------------------------------ pixel / fix-up layer
def pixel_encode(img, X=0, flags=F_BOND, base=None, hint=None, strip_rows=0, init=None):
    """Returns (list of strip byte strings, rec). rec = exactly what the receiver will rebuild."""
    img = _u8(img); base = _u8(base); hint = _u8(hint)
    h, w, ch = shape3(img)
    par = np.array([w, h, ch, X, flags, strip_rows], np.int32)
    nstrip = 1 if strip_rows <= 0 or strip_rows >= h else (h + strip_rows - 1) // strip_rows
    sizes = np.zeros(nstrip, np.uint32)
    rec = np.zeros_like(img)
    cap = img.size * 2 + 4096 + nstrip * 64
    out = np.zeros(cap, np.uint8)
    init_a = None if init is None else np.ascontiguousarray(init, np.uint16)
    n = lib().bhp_encode(_ptr(img), _ptr(base), _ptr(hint), _ptr(par), _ptr(init_a), _ptr(out), cap, _ptr(sizes), _ptr(rec))
    if n == 0 and img.size:
        raise RuntimeError("pixel encode failed (bad parameters?)")
    strips, off = [], 0
    for s in sizes:
        strips.append(out[off:off + s].tobytes()); off += int(s)
    return strips, rec


def pixel_decode(strips, shape, X=0, flags=F_BOND, base=None, hint=None, strip_rows=0, init=None, strip_ok=None):
    """strips: list of bytes (None = lost). Returns (rec, known_mask)."""
    h, w = shape[:2]; ch = 1 if len(shape) == 2 else shape[2]
    par = np.array([w, h, ch, X, flags, strip_rows], np.int32)
    sizes = np.array([0 if s is None else len(s) for s in strips], np.uint32)
    ok = np.array([0 if s is None else 1 for s in strips], np.uint8)
    if strip_ok is not None:
        ok &= np.asarray(strip_ok, np.uint8)
    data = np.frombuffer(b"".join(s for s in strips if s is not None) + b"\0" * 8, np.uint8).copy()
    rec = np.zeros(shape, np.uint8); known = np.zeros((h, w), np.uint8)
    base = _u8(base); hint = _u8(hint)
    init_a = None if init is None else np.ascontiguousarray(init, np.uint16)
    lib().bhp_decode(_ptr(data), _ptr(sizes), _ptr(ok), _ptr(base), _ptr(hint), _ptr(par), _ptr(init_a), _ptr(rec), _ptr(known))
    return rec, known


def model_size():
    return lib().bhp_model_size()


def final_odds(img, X=0, flags=F_BOND, base=None):
    img = _u8(img); h, w, ch = shape3(img)
    par = np.array([w, h, ch, X, flags, 0], np.int32)
    out = np.zeros(2 * model_size(), np.uint16)
    lib().bhp_final_odds(_ptr(img), _ptr(_u8(base)), _ptr(par), _ptr(out))
    return out


# ------------------------------------------------------------------ wavelet base
def wavelet_encode(img, steps, levels=5, theta=97, rho=20):
    img = _u8(img); h, w, ch = shape3(img)
    st = np.ascontiguousarray(steps, np.int32)
    cap = img.size * 2 + 4096
    out = np.zeros(cap, np.uint8); rec = np.zeros_like(img)
    n = lib().bhw_encode(_ptr(img), w, h, ch, levels, _ptr(st), theta, rho, _ptr(out), cap, _ptr(rec))
    return out[:n].tobytes(), rec


def wavelet_decode(data, shape, steps, levels=5, rho=20):
    h, w = shape[:2]; ch = 1 if len(shape) == 2 else shape[2]
    st = np.ascontiguousarray(steps, np.int32)
    d = np.frombuffer(bytes(data) + b"\0" * 8, np.uint8).copy()
    rec = np.zeros(shape, np.uint8)
    lib().bhw_decode(_ptr(d), len(data), w, h, ch, levels, _ptr(st), rho, _ptr(rec))
    return rec


def wavelet_encode_split(img, steps, levels=5, theta=97, rho=20):
    """Survival dial for the base: one byte string per level group (LL first, then coarse to fine)."""
    img = _u8(img); h, w, ch = shape3(img)
    st = np.ascontiguousarray(steps, np.int32)
    cap = img.size * 8 + 65536 * (levels + 1)
    out = np.zeros(cap, np.uint8); rec = np.zeros_like(img); sizes = np.zeros(levels + 1, np.uint32)
    n = lib().bhw_encode_split(_ptr(img), w, h, ch, levels, _ptr(st), theta, rho, _ptr(out), cap, _ptr(sizes), _ptr(rec))
    if n == 0:
        raise RuntimeError("split wavelet encode: buffer too small")
    groups, off = [], 0
    for s_ in sizes:
        groups.append(out[off:off + int(s_)].tobytes()); off += int(s_)
    return groups, rec


def wavelet_decode_split(groups, ngood, shape, steps, levels=5, rho=20):
    """groups: list of byte strings; only the first ngood are used (the rest count as lost)."""
    h, w = shape[:2]; ch = 1 if len(shape) == 2 else shape[2]
    st = np.ascontiguousarray(steps, np.int32)
    use = [g if (i < ngood and g is not None) else b"" for i, g in enumerate(groups)]
    sizes = np.array([len(g) for g in use], np.uint32)
    d = np.frombuffer(b"".join(use) + b"\0" * 8, np.uint8).copy()
    rec = np.zeros(shape, np.uint8)
    lib().bhw_decode_split(_ptr(d), _ptr(sizes), ngood, w, h, ch, levels, _ptr(st), rho, _ptr(rec))
    return rec


def dwt(plane, levels, inverse=False):
    p = np.ascontiguousarray(plane, np.int32).copy()
    lib().bhw_dwt(_ptr(p), p.shape[1], p.shape[0], levels, int(inverse))
    return p


# ------------------------------------------------------------------ small integer maps, motion
def ints_encode(v, w=0):
    v = np.ascontiguousarray(v, np.int32).ravel()
    cap = v.size * 8 + 64; out = np.zeros(cap, np.uint8)
    n = lib().bhint_encode(_ptr(v), v.size, w, _ptr(out), cap)
    return out[:n].tobytes()


def ints_decode(data, n, w=0):
    v = np.zeros(n, np.int32); d = np.frombuffer(bytes(data) + b"\0" * 8, np.uint8).copy()
    lib().bhint_decode(_ptr(d), len(data), n, w, _ptr(v))
    return v


def motion_search(cur, ref, bs=16, rng=16, lam=4):
    cur = _u8(cur); ref = _u8(ref); h, w = cur.shape
    nb = ((w + bs - 1) // bs) * ((h + bs - 1) // bs)
    mv = np.zeros(2 * nb, np.int32)
    lib().bh_me(_ptr(cur), _ptr(ref), w, h, bs, rng, lam, _ptr(mv))
    return mv


def motion_copy(ref, mv, bs=16):
    ref = _u8(ref); h, w = ref.shape; out = np.zeros_like(ref)
    lib().bh_mc(_ptr(ref), w, h, bs, _ptr(np.ascontiguousarray(mv, np.int32)), _ptr(out))
    return out
