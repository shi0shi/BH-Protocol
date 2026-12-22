#!/usr/bin/env python3
"""
ccsds_test.py - BH against CCSDS 121 (the deep-space lossless standard) on REAL NASA SMAP data (Nov 16, 2026).

CCSDS 121.0-B ("Lossless Data Compression", Rice coding) is what space missions actually use, so this is
the comparison NASA reviewers would ask for. The CCSDS side is libaec, the standard open-source CCSDS 121
library (used by HDF5 and weather-data formats), called here through ctypes: not written for this test.
Every CCSDS chunk is decoded back by libaec and checked; every BH batch is decoded back and checked.

Both sides compress the same thing: 'chunks' of N rows (N seconds), each chunk decodable on its own
(so a lost packet loses only its own chunk), both restart from a full value at the start of each chunk
(CCSDS: reference sample; BH: keyframe row), and both get the same 5-byte frame per chunk.

  BH per row       = BHO Nov 15 (one packet per second, the Uno code)
  BH batch N       = N rows in one packet: keyframe row, then each row as the Uno's skip code, one slot
                     stream, padded once at the end (a row with no change costs one slot)
  CCSDS 121, N     = libaec on the same chunk (sensor channel as one stream, the 24 flag channels as a
                     second stream), unit-delay prediction, block size 8, one reference per channel

Run: python3 ccsds_test.py path/to/SMAP_train.npy [out_dir]
"""
import ctypes
import ctypes.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bhe_ref as B             # noqa: E402  (slot numbers: put_num / get_num, the Uno's 'ue' code)
import bh_formats as F          # noqa: E402

# ------------------------------------------------------------------ libaec (CCSDS 121)
AEC_DATA_PREPROCESS, AEC_DATA_MSB = 8, 4


class AecStream(ctypes.Structure):
    _fields_ = [("next_in", ctypes.c_void_p), ("avail_in", ctypes.c_size_t), ("total_in", ctypes.c_size_t),
                ("next_out", ctypes.c_void_p), ("avail_out", ctypes.c_size_t), ("total_out", ctypes.c_size_t),
                ("bits_per_sample", ctypes.c_uint), ("block_size", ctypes.c_uint), ("rsi", ctypes.c_uint),
                ("flags", ctypes.c_uint), ("state", ctypes.c_void_p)]


LIB = ctypes.CDLL(ctypes.util.find_library("aec") or "libaec.so.0")


def _run(fn, data, bits, out_size, block, rsi):
    inb = ctypes.create_string_buffer(bytes(data), len(data))
    outb = ctypes.create_string_buffer(out_size)
    s = AecStream()
    s.next_in, s.avail_in = ctypes.addressof(inb), len(data)
    s.next_out, s.avail_out = ctypes.addressof(outb), out_size
    s.bits_per_sample, s.block_size, s.rsi = bits, block, rsi
    s.flags = AEC_DATA_PREPROCESS | AEC_DATA_MSB
    rc = fn(ctypes.byref(s))
    if rc != 0:
        raise RuntimeError(f"libaec error {rc}")
    return outb.raw[:s.total_out]


def ccsds_encode(samples, bits, block=8):
    w = 1 if bits <= 8 else 2
    raw = b"".join(int(v).to_bytes(w, "big") for v in samples)
    rsi = max(1, (len(samples) + block - 1) // block)          # one reference sample per chunk
    enc = _run(LIB.aec_buffer_encode, raw, bits, len(raw) * 2 + 64, block, rsi)
    dec = _run(LIB.aec_buffer_decode, enc, bits, len(raw), block, rsi)
    assert dec == raw, "libaec round trip failed"
    return enc


# ------------------------------------------------------------------ BH batch (N rows, one packet)
def bh_batch_encode(rows):
    """rows: list of int lists. Row 0 = keyframe (every value); then each row = skip/change pairs + final skip."""
    slots = []
    for v in rows[0]:
        B.put_num(slots, F.zz(v), "ue")
    for prev, cur in zip(rows, rows[1:]):
        idx = 0
        for c, (p, x) in enumerate(zip(prev, cur)):
            if x != p:
                B.put_num(slots, c - idx, "ue")
                B.put_num(slots, F.zz(x - p), "ue")
                idx = c + 1
        B.put_num(slots, len(cur) - idx, "ue")
    slots += [0] * (-len(slots) % 3)
    return slots


def bh_batch_decode(slots, n_rows, nch):
    it = iter(slots)
    rows = [[B._unzz(B.get_num(it, "ue")) for _ in range(nch)]]
    for _ in range(n_rows - 1):
        cur, i = list(rows[-1]), 0
        while True:
            k = B.get_num(it, "ue")
            if i + k == nch:
                break
            cur[i + k] += B._unzz(B.get_num(it, "ue"))
            i += k + 1
        rows.append(cur)
    return rows


def main():
    path = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else HERE
    raw = np.load(path, allow_pickle=False)
    test = raw[len(raw) // 2:]
    lines = ["BH vs CCSDS 121 (deep-space lossless standard, via libaec) on REAL NASA SMAP data (Nov 16, 2026)",
             f"{len(test):,} rows (second half of SMAP_train), 1 sensor + 24 on/off flags. Every chunk decoded back and checked.",
             "Bytes per row (= per second). 'total' adds one 5-byte frame (sync + header + CRC) per packet.", ""]
    for bits in (12, 16):
        q = test.copy()
        q[:, 0] = np.round((test[:, 0] + 1) / 2 * (2 ** bits - 1))
        data = q.astype(np.int64)
        n = len(data)
        lines.append(f"--- sensor as {bits}-bit steps")
        lines.append(f"  {'way':<48}{'delay':>9}{'body/row':>10}{'total/row':>11}")
        per_row_body = {12: 4.06, 16: 4.60}[bits]                    # from real_telemetry_results.txt (Nov 15)
        lines.append(f"  {'BHO per row (Uno code, Nov 15)':<48}{'1 s':>9}{per_row_body:>10.2f}{per_row_body + 5:>11.2f}")
        for N in (8, 16, 64, 256):
            bh_bytes = cc_bytes = 0
            chunks = 0
            for a in range(0, n - N + 1, N):
                chunk = data[a:a + N]
                rows = chunk.tolist()
                slots = bh_batch_encode(rows)
                assert bh_batch_decode(slots, N, chunk.shape[1]) == rows
                bh_bytes += 2 * len(slots) // 3
                s_enc = ccsds_encode(chunk[:, 0], bits)
                f_enc = ccsds_encode(chunk[:, 1:].T.reshape(-1), 1)   # flags: channel after channel
                cc_bytes += len(s_enc) + len(f_enc)
                chunks += 1
            rows_done = chunks * N
            for name, b in ((f"BH batch, {N} rows per packet", bh_bytes), (f"CCSDS 121 (libaec), {N} rows per packet", cc_bytes)):
                lines.append(f"  {name:<48}{str(N) + ' s':>9}{b / rows_done:>10.2f}{(b + 5 * chunks) / rows_done:>11.2f}")
        lines.append("")
    lines += ["NOTES",
              "- CCSDS 121 is a batch coder: it needs a block of samples, so a packet waits N seconds. BH per row sends every second.",
              "- Both restart from a full value in every packet, so every packet decodes on its own (a lost packet loses only itself).",
              "- CCSDS here = the core Rice coder only (no CCSDS packet headers, which add 6+ bytes); both sides get the same 5-byte frame.",
              "- One real data set (mostly flags that rarely change). Many-sensor data (MSL) is the next test."]
    txt = "\n".join(lines)
    open(os.path.join(outdir, "ccsds_results.txt"), "w").write(txt + "\n")
    print(txt)


RUN_MAIN = True


# ====================================================================== BH-R: BH batch with Rice blocks (Nov 16)
class Bits:
    def __init__(self):
        self.b = []

    def put(self, v, n):
        for i in range(n - 1, -1, -1):
            self.b.append((v >> i) & 1)

    def ue5(self, v):                                    # a BH slot number (Uno 'ue' code) as bits
        s = []
        B.put_num(s, v, "ue")
        for x in s:
            self.put(x, 5)

    def nodes(self):                                     # pad to a whole 16-bit node, like every BH packet
        return len(self.b) + (-len(self.b) % 16)


class BitReader:
    def __init__(self, bits):
        self.b, self.i = bits, 0

    def get(self, n):
        v = 0
        for _ in range(n):
            v = v << 1 | self.b[self.i]
            self.i += 1
        return v

    def ue5(self):
        class It:
            def __init__(s, r):
                s.r = r

            def __iter__(s):
                return s

            def __next__(s):
                return s.r.get(5)
        return B.get_num(It(self), "ue")


J = 8                                                    # Rice block size, the same as CCSDS above
ZERO = 15                                                # block code "every change in this block is 0"


SECOND = 14                                              # block code "pairs of tiny numbers" (CCSDS second extension)


def _gamma(w, n):                                        # Elias gamma: small run lengths cost few bits
    L = n.bit_length()
    w.put(0, L - 1)
    w.put(n, L)


def _ungamma(r):
    L = 1
    while r.get(1) == 0:
        L += 1
    return (1 << (L - 1)) | r.get(L - 1)


def _pairs(vals):
    v = list(vals) + [0] * (len(vals) % 2)
    return [(a + b) * (a + b + 1) // 2 + b for a, b in zip(v[::2], v[1::2])]


def _rice_block(vals):
    """best code for this block, like CCSDS option selection; returns (code, cost in bits)"""
    best = None
    for k in range(0, 14):
        c = 4 + sum((v >> k) + 1 + k for v in vals)
        if best is None or c < best[1]:
            best = (k, c)
    sec = 4 + sum(b + 1 for b in _pairs(vals))
    if sec < best[1]:
        best = (SECOND, sec)
    return best


def bhr_encode(rows, widths):
    """rows: N lists of channel values; widths: bits per channel from the library (12 or 16 for the
    sensor, 1 for an on/off flag). Packet = keyframe row at library width, the list of channels that
    changed at all in this packet (skip code), then each changed channel's changes in blocks of 8:
    a run of all-zero blocks = one code + its length; otherwise the best Rice size k, or pairs."""
    w = Bits()
    for v, n in zip(rows[0], widths):
        w.put(v, n)                                      # range-aware keyframe: a flag costs 1 bit
    nch = len(widths)
    changed = [c for c in range(nch) if any(r[c] != p[c] for p, r in zip(rows, rows[1:]))]
    idx = 0
    for c in changed:
        w.ue5(c - idx)
        idx = c + 1
    w.ue5(nch - idx)                                     # end of the changed list
    for c in changed:
        res = [F.zz(r[c] - p[c]) for p, r in zip(rows, rows[1:])]
        blocks = [res[a:a + J] for a in range(0, len(res), J)]
        i = 0
        while i < len(blocks):
            if not any(blocks[i]):
                run = 1
                while i + run < len(blocks) and not any(blocks[i + run]):
                    run += 1
                w.put(ZERO, 4)
                _gamma(w, run)
                i += run
                continue
            blk = blocks[i]
            k, _ = _rice_block(blk)
            w.put(k, 4)
            if k == SECOND:
                for b in _pairs(blk):
                    w.put((1 << (b + 1)) - 2, b + 1)
            else:
                for v in blk:
                    q = v >> k
                    w.put((1 << (q + 1)) - 2, q + 1)     # q ones then a zero
                    w.put(v & ((1 << k) - 1), k)
            i += 1
    return w


def _unary(r):
    q = 0
    while r.get(1):
        q += 1
    return q


def bhr_decode(bits, n_rows, widths):
    r = BitReader(bits)
    nch = len(widths)
    first = [r.get(n) for n in widths]
    changed, idx = [], 0
    while True:
        k = r.ue5()
        if idx + k == nch:
            break
        changed.append(idx + k)
        idx += k + 1
    rows = [list(first) for _ in range(n_rows)]
    for c in changed:
        res = []
        while len(res) < n_rows - 1:
            k = r.get(4)
            if k == ZERO:
                for _ in range(_ungamma(r)):
                    res += [0] * min(J, n_rows - 1 - len(res))
                continue
            m = min(J, n_rows - 1 - len(res))
            if k == SECOND:
                vals = []
                for _ in range((m + 1) // 2):
                    b = _unary(r)
                    s_ = 0
                    while (s_ + 1) * (s_ + 2) // 2 <= b:
                        s_ += 1
                    bb = b - s_ * (s_ + 1) // 2
                    vals += [s_ - bb, bb]
                res += vals[:m]
                continue
            for _ in range(m):
                res.append(_unary(r) << k | r.get(k))
        v = first[c]
        for t, z in enumerate(res, 1):
            v += B._unzz(z)
            rows[t][c] = v
    return rows


def main_bhr():
    path = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else HERE
    raw = np.load(path, allow_pickle=False)
    test = raw[len(raw) // 2:]
    lines = ["", "BH-R (Nov 16): BH batch + 'which channels changed' list + 1-bit flags + Rice blocks of 8 (+ zero-block runs and pairs), vs CCSDS 121",
             f"  {'way':<48}{'delay':>9}{'body/row':>10}{'total/row':>11}"]
    for bits in (12, 16):
        q = test.copy()
        q[:, 0] = np.round((test[:, 0] + 1) / 2 * (2 ** bits - 1))
        data = q.astype(np.int64)
        widths = [bits] + [1] * (data.shape[1] - 1)
        lines.append(f"--- sensor as {bits}-bit steps")
        for N in (8, 16, 64, 256):
            bh = cc = chunks = 0
            for a in range(0, len(data) - N + 1, N):
                chunk = data[a:a + N]
                rows = chunk.tolist()
                w = bhr_encode(rows, widths)
                assert bhr_decode(w.b, N, widths) == rows, "BH-R round trip failed"
                bh += w.nodes() // 8
                cc += len(ccsds_encode(chunk[:, 0], bits)) + len(ccsds_encode(chunk[:, 1:].T.reshape(-1), 1))
                chunks += 1
            rr = chunks * N
            lines.append(f"  {'BH-R, ' + str(N) + ' rows per packet':<48}{str(N) + ' s':>9}{bh / rr:>10.2f}{(bh + 5 * chunks) / rr:>11.2f}")
            lines.append(f"  {'CCSDS 121 (libaec), ' + str(N) + ' rows per packet':<48}{str(N) + ' s':>9}{cc / rr:>10.2f}{(cc + 5 * chunks) / rr:>11.2f}")
            print(lines[-2]); print(lines[-1], flush=True)
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "ccsds_results.txt"), "a") as f:
        f.write(txt + "\n")


if __name__ == "__main__" and len(sys.argv) > 1 and os.environ.get("BHR_ONLY"):
    main_bhr()


if __name__ == "__main__" and not os.environ.get("BHR_ONLY"):
    main()
    main_bhr()
