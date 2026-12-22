"""bhtp.py - Python side of BHT-P (bhtp.c): BH text with a predictor. Builds the C library on first use (gcc)."""
import ctypes
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(HERE, "bhtp.c")
_LIB = os.path.join(HERE, "libbhtp.dll" if sys.platform == "win32" else "libbhtp.so")
P = ctypes.c_void_p
_lib = None


def lib():
    global _lib
    if _lib is None:
        if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
            subprocess.run([os.environ.get("CC", "gcc"), "-O2", "-shared", "-fPIC", "-o", _LIB, _SRC], check=True)
        L = ctypes.CDLL(_LIB)
        L.bhtp_new.restype = P; L.bhtp_new.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.bhtp_free.argtypes = [P]
        L.bhtp_set_learn.argtypes = [P, ctypes.c_int]
        L.bhtp_use_teacher.argtypes = [P, ctypes.c_int]
        L.bhtp_set_teacher.restype = ctypes.c_int
        L.bhtp_set_teacher.argtypes = [P, P, P, P, P, P, P]
        L.bhtp_encode.restype = ctypes.c_size_t
        L.bhtp_encode.argtypes = [P, ctypes.c_char_p, ctypes.c_size_t, P, ctypes.c_size_t]
        L.bhtp_decode.restype = ctypes.c_long
        L.bhtp_decode.argtypes = [P, ctypes.c_char_p, ctypes.c_size_t, P, ctypes.c_size_t]
        L.bhtp_train.argtypes = [P, ctypes.c_char_p, ctypes.c_size_t]
        L.bhtp_begin.argtypes = [P]
        L.bhtp_feed.argtypes = [P, ctypes.c_int]
        L.bhtp_next_odds.argtypes = [P, P]
        _lib = L
    return _lib


class Model:
    """One side of a BHT-P link (sender and receiver each keep one, and they stay identical)."""

    def __init__(self, nbits=22, limit=127, lr=6):
        self.h = lib().bhtp_new(nbits, limit, lr)
        self._keep = []

    def __del__(self):
        try:
            lib().bhtp_free(self.h)
        except Exception:
            pass

    def learn(self, on=True):
        lib().bhtp_set_learn(self.h, int(on))

    def train(self, texts):
        for t in texts:
            b = t.encode("utf-8") if isinstance(t, str) else t
            lib().bhtp_train(self.h, b, len(b))

    def encode(self, msg):
        b = msg.encode("utf-8") if isinstance(msg, str) else msg
        assert b"\n" not in b, "a message can't contain a newline (it marks the end)"
        cap = len(b) * 2 + 64
        out = np.zeros(cap, np.uint8)
        n = lib().bhtp_encode(self.h, b, len(b), out.ctypes.data, cap)
        assert n <= cap
        return out[:n].tobytes()

    def decode(self, data, maxlen=1 << 16):
        out = np.zeros(maxlen, np.uint8)
        n = lib().bhtp_decode(self.h, data, len(data), out.ctypes.data, maxlen)
        if n < 0:
            raise ValueError("message did not end (damaged?)")
        return out[:n].tobytes()

    def set_teacher(self, t):
        """t: dict from bht_teacher.py (int arrays)."""
        hdr = np.array([t["TL"], t["TE"], t["TH"], t["sh1"], t["sh2"]], np.int32)
        arrs = [np.ascontiguousarray(t[k], dt) for k, dt in
                (("emb", np.int8), ("w1", np.int8), ("b1", np.int32), ("w2", np.int8), ("b2", np.int32))]
        self._keep = [hdr] + arrs
        r = lib().bhtp_set_teacher(self.h, hdr.ctypes.data, *[a.ctypes.data for a in arrs])
        if r:
            raise ValueError("teacher too big for the C core")

    def use_teacher(self, on=True):
        lib().bhtp_use_teacher(self.h, int(on))

    # Oct 22: ask for the odds of every next letter (used by the mind-keyboard test)
    def begin(self):
        """Start a new message (same start as encode/decode)."""
        lib().bhtp_begin(self.h)

    def feed(self, text):
        """Add letters to the current message (learns from them only if learn is on)."""
        for c in (text.encode("utf-8") if isinstance(text, str) else text):
            lib().bhtp_feed(self.h, c)

    def next_odds(self):
        """P(next byte) for all 256 bytes (newline = the message ends). Nothing changes in the model."""
        out = np.zeros(256, np.float64)
        lib().bhtp_next_odds(self.h, out.ctypes.data)
        return out
