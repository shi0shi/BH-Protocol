#!/usr/bin/env python3
"""bhi.py - the BH Image file format (.bhi), version 1. Shio's format, built Oct 21, 2026.

USE
  python bhi.py encode photo.png photo.bhi            exact (every pixel bit-for-bit)
  python bhi.py encode photo.png photo.bhi --x 4      promise: every pixel within 4/255 of the original
  python bhi.py decode photo.bhi back.png             turn it back into a normal picture to view
  python bhi.py info photo.bhi                        show what's inside (size, mode, promise, checks)

FILE LAYOUT (all numbers big-endian)
  8 bytes  signature  89 42 48 49 0D 0A 1A 0A   ("\\x89BHI\\r\\n\\x1a\\n": catches text-mode damage, like PNG)
  then chunks, each:  [length u32][type 4 letters][data][CRC-32 of type+data]   <- the BELT: every chunk is checked
    HEAD  width u32, height u32, channels u8 (1 grey / 3 colour), mode u8 (0 exact / 1 promise),
          X u8 (promise size), bond u8 (1 = red/blue ride on green), coder u8 (1 = BH range coder v1)
    PROM  the promise in plain words, e.g. "every pixel within 4/255 of the original"  (never-wrong label)
    META  optional notes (key=value lines, UTF-8)
    DATA  the coded pixels
    END   empty; marks a complete file
  A reader refuses any file whose chunk check fails, instead of showing a wrong picture (never-wrong rule).
"""
import ctypes
import os
import struct
import subprocess
import sys
import zlib

import numpy as np
from PIL import Image

SIG = b"\x89BHI\r\n\x1a\n"
HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "libbhi.so")


def _lib():
    src = os.path.join(HERE, "bhi_core.c")
    if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(src):
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", LIB, src], check=True)
    lib = ctypes.CDLL(LIB)
    lib.bhi_encode.restype = ctypes.c_size_t
    lib.bhi_encode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_void_p, ctypes.c_size_t]
    lib.bhi_decode.restype = ctypes.c_int
    lib.bhi_decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.c_void_p]
    return lib


def _chunk(kind, data):
    t = kind.encode("ascii")
    return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)


def encode_array(px, X=0, bond=True, meta=None):
    px = np.ascontiguousarray(px, dtype=np.uint8)
    h, w = px.shape[:2]; ch = 1 if px.ndim == 2 else px.shape[2]
    if ch not in (1, 3):
        raise ValueError("grey or RGB only in v1")
    if not 0 <= X <= 127:
        raise ValueError("X must be 0-127")
    lib = _lib(); cap = px.size * 2 + 1024
    out = np.zeros(cap, np.uint8)
    n = lib.bhi_encode(px.ctypes.data, w, h, ch, X, int(bond), out.ctypes.data, cap)
    if n > cap:
        raise RuntimeError("buffer too small")
    head = struct.pack(">IIBBBBB", w, h, ch, 1 if X else 0, X, int(bond and ch == 3), 1)
    prom = ("exact: every pixel identical to the original" if X == 0 else
            f"every pixel within {X}/255 of the original").encode()
    body = _chunk("HEAD", head) + _chunk("PROM", prom)
    if meta:
        body += _chunk("META", "\n".join(f"{k}={v}" for k, v in meta.items()).encode("utf-8"))
    return SIG + body + _chunk("DATA", out[:n].tobytes()) + _chunk("END ", b"")


def read_chunks(blob):
    if blob[:8] != SIG:
        raise ValueError("not a .bhi file (signature wrong)")
    pos, chunks = 8, {}
    while pos < len(blob):
        if pos + 8 > len(blob):
            raise ValueError("file cut off (incomplete chunk)")
        n, = struct.unpack(">I", blob[pos:pos + 4]); kind = blob[pos + 4:pos + 8].decode("ascii", "replace")
        data = blob[pos + 8:pos + 8 + n]
        if len(data) != n or pos + 12 + n > len(blob):
            raise ValueError("file cut off")
        crc, = struct.unpack(">I", blob[pos + 8 + n:pos + 12 + n])
        if zlib.crc32(blob[pos + 4:pos + 8 + n]) & 0xFFFFFFFF != crc:
            raise ValueError(f"chunk {kind!r} failed its check: file is damaged, refusing to show it")
        chunks[kind] = data; pos += 12 + n
        if kind == "END ":
            break
    for need in ("HEAD", "DATA", "END "):
        if need not in chunks:
            raise ValueError(f"missing {need.strip()} chunk")
    return chunks


def decode_bytes(blob):
    c = read_chunks(blob)
    w, h, ch, mode, X, bond, coder = struct.unpack(">IIBBBBB", c["HEAD"])
    if coder != 1:
        raise ValueError(f"unknown coder {coder}")
    out = np.zeros((h, w, ch) if ch == 3 else (h, w), np.uint8)
    d = np.frombuffer(c["DATA"], np.uint8)
    _lib().bhi_decode(d.ctypes.data, len(d), w, h, ch, X, bond, out.ctypes.data)
    return out, dict(width=w, height=h, channels=ch, mode="promise" if mode else "exact", X=X, bond=bool(bond),
                     promise=c.get("PROM", b"").decode(), meta=c.get("META", b"").decode())


def load_image(path):
    im = Image.open(path)
    return np.array(im.convert("L" if im.mode in ("L", "I;16", "1") else "RGB"))


def main(argv):
    if len(argv) < 2 or argv[0] not in ("encode", "decode", "info"):
        print(__doc__); return 1
    cmd = argv[0]
    if cmd == "encode":
        X = int(argv[argv.index("--x") + 1]) if "--x" in argv else 0
        px = load_image(argv[1])
        blob = encode_array(px, X, bond="--no-bond" not in argv, meta={"source": os.path.basename(argv[1])})
        open(argv[2], "wb").write(blob)
        print(f"{argv[2]}: {len(blob):,} bytes ({8 * len(blob) / (px.shape[0] * px.shape[1]):.2f} bits per pixel)")
    elif cmd == "decode":
        px, info = decode_bytes(open(argv[1], "rb").read())
        Image.fromarray(px).save(argv[2]); print(f"{argv[2]}: {info['width']}x{info['height']}, {info['promise']}")
    else:
        blob = open(argv[1], "rb").read(); px, info = decode_bytes(blob)
        print(f"{argv[1]}: {len(blob):,} bytes, all chunk checks passed")
        for k, v in info.items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
