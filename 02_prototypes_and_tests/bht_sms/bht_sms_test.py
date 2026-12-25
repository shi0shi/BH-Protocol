#!/usr/bin/env python3
"""
bht_sms_test.py - BHT on real text messages, one message at a time.

DATA: SMS Spam Collection (Almeida, Gomez Hidalgo & Yamakami, 2011; UCI). Only the 4,827 "ham" messages
(real people texting, mostly Singapore and UK, slang like "u", "lar", "wat"). Spam is left out.
Messages 1-2,400 = TRAINING (only used by the "warm" methods to learn), 2,401-4,827 = TEST.
Every number below is from the TEST messages only.

EACH MESSAGE IS SENT ON ITS OWN (like a text). Two groups:

COLD - nothing learned from this person's or anyone's texts; only a built-in library:
  UTF-8             plain text bytes
  GSM 7-bit         the real SMS standard (160 letters in 140 bytes; any emoji/odd letter -> UCS-2, 2 B/letter)
  deflate           zip-style, each message alone
  zstd -19          each message alone (magicless frame, no checksum: the smallest zstd can go)
  Brotli -q11       each message alone; has a built-in 120 KB English/web dictionary (closest rival to BHT v4)
  BHT v4 nodes      bht_codec.py: 32,768-word dictionary, prefixes, suffixes, chunks; 2-byte nodes
WARM - allowed to learn from the 2,400 training messages and/or from the conversation so far:
  zstd + dictionary         dictionary trained on the training texts (best-known trick for short messages)
  WebSocket deflate stream  permessage-deflate: one long session, keeps history (starts empty at test start)
  zstd stream               one long session, warm context, flushed every message (starts empty at test start)
  BHT stream cold           bht_logs.py coder (templates, word memory, arithmetic coder), learns as it goes
  BHT stream + profile      same coder, but both sides first load a profile learned from the training texts
  BHT stream + safe profile profile with the remembered words wiped (only odds and templates kept)

Every BHT message is decoded back and checked to be exactly the original.

PREDICTIONS (written before running):
  Q1. Cold: BHT v4 beats deflate and zstd per message (they have no built-in dictionary).
  Q2. Cold: BHT v4 vs Brotli is close (both lean on an English dictionary). Unknown who wins.
  Q3. Cold: BHT v4 does NOT beat GSM 7-bit by much on slang-heavy texts (slang isn't in the dictionary).
  Q4. Warm: BHT stream + profile beats zstd + dictionary.
"""
import copy
import ctypes as C
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np

BH = Path(sys.argv[1])            # BH_MASTER folder
DATA = Path(sys.argv[2])          # folder with sms.tsv, zstd/, brotli/
sys.path.insert(0, str(BH / "01_whitepaper_vocab_early_code/08_bht_text_dialect"))
sys.path.insert(0, str(BH / "02_prototypes_and_tests"))
import bht_codec as V4            # noqa: E402
from bht_logs import BHT          # noqa: E402
from bhg_v3_photo import Coder    # noqa: E402

# ---------------------------------------------------------------------------- libraries via ctypes
Z = C.CDLL(str(DATA / "zstd/lib/libzstd.so"))
BR = C.CDLL(str(DATA / "brotli/out/libbrotlienc.so"))
Z.ZSTD_compressBound.restype = C.c_size_t
Z.ZSTD_createCCtx.restype = C.c_void_p
Z.ZSTD_isError.argtypes = [C.c_size_t]
Z.ZSTD_compressCCtx.restype = C.c_size_t
Z.ZSTD_compressCCtx.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t, C.c_int]
Z.ZSTD_compress2.restype = C.c_size_t
Z.ZSTD_compress2.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t]
Z.ZSTD_CCtx_setParameter.argtypes = [C.c_void_p, C.c_int, C.c_int]
Z.ZSTD_CCtx_setParameter.restype = C.c_size_t
Z.ZSTD_CCtx_loadDictionary.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
Z.ZSTD_CCtx_loadDictionary.restype = C.c_size_t
Z.ZDICT_trainFromBuffer.restype = C.c_size_t
Z.ZDICT_trainFromBuffer.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p, C.c_uint]
Z.ZDICT_isError.argtypes = [C.c_size_t]
Z.ZSTD_compressStream2.restype = C.c_size_t
Z.ZSTD_compressStream2.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int]
ZSTD_c_compressionLevel, ZSTD_c_contentSizeFlag, ZSTD_c_checksumFlag, ZSTD_c_dictIDFlag = 100, 200, 201, 202
ZSTD_c_format, MAGICLESS = 10, 1          # experimental param: drop the 4-byte magic number
ZSTD_e_flush = 1


class InBuf(C.Structure):
    _fields_ = [("src", C.c_void_p), ("size", C.c_size_t), ("pos", C.c_size_t)]


class OutBuf(C.Structure):
    _fields_ = [("dst", C.c_void_p), ("size", C.c_size_t), ("pos", C.c_size_t)]


def zstd_cctx(level=19, dictionary=None):
    cc = Z.ZSTD_createCCtx()
    for p, v in ((ZSTD_c_compressionLevel, level), (ZSTD_c_checksumFlag, 0), (ZSTD_c_dictIDFlag, 0),
                 (ZSTD_c_format, MAGICLESS)):
        r = Z.ZSTD_CCtx_setParameter(cc, p, v)
        assert not Z.ZSTD_isError(r), f"zstd param {p}"
    if dictionary is not None:
        assert not Z.ZSTD_isError(Z.ZSTD_CCtx_loadDictionary(cc, dictionary, len(dictionary)))
    return cc


def zstd_one(cc, b):
    out = C.create_string_buffer(Z.ZSTD_compressBound(len(b)) + 64)
    n = Z.ZSTD_compress2(cc, out, len(out), b, len(b))
    assert not Z.ZSTD_isError(n)
    return n


def zstd_train(samples, size):
    buf = b"".join(samples)
    sizes = (C.c_size_t * len(samples))(*[len(s) for s in samples])
    out = C.create_string_buffer(size)
    n = Z.ZDICT_trainFromBuffer(out, size, buf, sizes, len(samples))
    assert not Z.ZDICT_isError(n), "dictionary training failed"
    return out.raw[:n]


def zstd_stream_sizes(msgs):
    cc = zstd_cctx(19)
    Z.ZSTD_CCtx_setParameter(cc, ZSTD_c_contentSizeFlag, 0)
    out = C.create_string_buffer(1 << 16)
    sizes = []
    for b in msgs:
        src = C.create_string_buffer(b, len(b))
        ib, ob = InBuf(C.cast(src, C.c_void_p), len(b), 0), OutBuf(C.cast(out, C.c_void_p), len(out), 0)
        while True:
            r = Z.ZSTD_compressStream2(cc, C.byref(ob), C.byref(ib), ZSTD_e_flush)
            assert not Z.ZSTD_isError(r)
            if r == 0:
                break
        sizes.append(ob.pos)
    return sizes


BR.BrotliEncoderCompress.restype = C.c_int
BR.BrotliEncoderCompress.argtypes = [C.c_int, C.c_int, C.c_int, C.c_size_t, C.c_char_p,
                                     C.POINTER(C.c_size_t), C.c_void_p]


def brotli_one(b):
    cap = len(b) + 1024
    out = C.create_string_buffer(cap)
    n = C.c_size_t(cap)
    assert BR.BrotliEncoderCompress(11, 22, 1, len(b), b, C.byref(n), out) == 1   # mode 1 = TEXT
    return n.value


# ---------------------------------------------------------------------------- GSM 03.38
GSM_BASIC = ("@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞ\x1bÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?"
             "¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà")
GSM_EXT = set("^{}\\[~]|€\f")
GSM_SET = set(GSM_BASIC) - {"\x1b"}


def gsm_bytes(s):
    if all(ch in GSM_SET or ch in GSM_EXT for ch in s):
        septets = sum(2 if ch in GSM_EXT else 1 for ch in s)
        return math.ceil(septets * 7 / 8), septets, True
    units = len(s.encode("utf-16-le")) // 2
    return units * 2, units, False


def sms_parts_gsm(s):
    _, n, is7 = gsm_bytes(s)
    if is7:
        return 1 if n <= 160 else math.ceil(n / 153)
    return 1 if n <= 70 else math.ceil(n / 67)


def sms_parts_binary(nbytes):
    return 1 if nbytes <= 140 else math.ceil(nbytes / 134)


# ---------------------------------------------------------------------------- BHT stream (logs coder)
def as_line(s):
    """BHT's log coder works on latin-1 strings; give it the UTF-8 bytes 1:1 so any text round-trips."""
    return s.encode("utf-8").decode("latin-1")


def learn(lines):
    st = BHT()
    for ln in lines:
        c = Coder()
        st.line(c, ln)
        c.finish()
    return st


def make_safe(st):
    s = copy.deepcopy(st)
    s.smru, s.words = [], {}
    for f in s.fields.values():
        f["mru"] = []
    return s


def bht_session(lines, profile=None):
    enc = copy.deepcopy(profile) if profile else BHT()
    dec = copy.deepcopy(profile) if profile else BHT()
    sizes = []
    for ln in lines:
        c = Coder()
        enc.line(c, ln)
        m = c.finish()
        assert dec.line(Coder(np.unpackbits(np.frombuffer(m, np.uint8)))) == ln, "BHT stream round trip failed"
        sizes.append(len(m))
    return sizes


# ---------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    rows = [ln.rstrip("\n").split("\t", 1) for ln in open(DATA / "sms.tsv", encoding="utf-8")]
    ham = [r[1] for r in rows if r[0] == "ham"]
    train, test = ham[:2400], ham[2400:]
    tb = [m.encode("utf-8") for m in test]
    res, parts = {}, {}

    res["UTF-8"] = [len(b) for b in tb]
    res["GSM 7-bit (real SMS)"] = [gsm_bytes(m)[0] for m in test]
    parts["GSM 7-bit (real SMS)"] = [sms_parts_gsm(m) for m in test]
    res["deflate, alone"] = [len(zlib.compress(b, 9, wbits=-15)) for b in tb]
    cc = zstd_cctx(19)
    res["zstd -19, alone"] = [zstd_one(cc, b) for b in tb]
    res["Brotli -q11, alone"] = [brotli_one(b) for b in tb]

    v4 = []
    for m in test:
        nodes = V4.encode(m)
        assert V4.decode(nodes) == m, "BHT v4 round trip failed: " + m
        v4.append(len(V4.to_bytes(nodes)))
    res["BHT v4 nodes, alone"] = v4
    cold_keys = list(res)

    dic = zstd_train([m.encode("utf-8") for m in train], 16384)
    ccd = zstd_cctx(19, dic)
    res["zstd + 16 KB dictionary"] = [zstd_one(ccd, b) for b in tb]
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    ws = []
    for b in tb:
        d = co.compress(b) + co.flush(zlib.Z_SYNC_FLUSH)
        ws.append(len(d) - 4 if d.endswith(b"\x00\x00\xff\xff") else len(d))   # RFC 7692 strips the tail
    res["WebSocket deflate stream"] = ws
    res["zstd stream (warm)"] = zstd_stream_sizes(tb)

    lines_tr, lines_te = [as_line(m) for m in train], [as_line(m) for m in test]
    res["BHT stream, cold"] = bht_session(lines_te)
    prof = learn(lines_tr)
    res["BHT stream + profile"] = bht_session(lines_te, prof)
    res["BHT stream + safe profile"] = bht_session(lines_te, make_safe(prof))
    warm_keys = [k for k in res if k not in cold_keys]

    for k in res:
        if k not in parts:
            parts[k] = [sms_parts_binary(n) for n in res[k]]

    n = len(test)
    utf = sum(res["UTF-8"])
    out = [__doc__.strip(), "",
           f"TEST: {n:,} messages, {utf:,} bytes of UTF-8, average {utf / n:.1f} bytes "
           f"(median {int(np.median(res['UTF-8']))}). Ran in {time.time() - t0:.0f} s.", ""]
    hdr = f"{'Method':30s} {'avg B/msg':>9s} {'vs UTF-8':>9s} {'vs GSM':>8s} {'first 50':>9s} {'SMS parts':>10s}"
    gsm = sum(res["GSM 7-bit (real SMS)"])
    for title, keys in (("COLD (each message alone, built-in library only)", cold_keys),
                        ("WARM (learned from training texts and/or the conversation so far)", warm_keys)):
        out += [title, hdr]
        for k in keys:
            s = sum(res[k])
            out.append(f"{k:30s} {s / n:9.1f} {s / utf:8.2f}x {s / gsm:7.2f}x "
                       f"{np.mean(res[k][:50]):9.1f} {sum(parts[k]):10,d}")
        out.append("")
    out.append("vs = size compared with that format (lower is better). 'first 50' = average bytes over the first 50")
    out.append("test messages (a conversation just starting). SMS parts = how many SMS it takes to send all test")
    out.append("messages (GSM: 160 letters per SMS; binary methods: 140 bytes per SMS, 134 when split).")

    # who wins message by message, cold
    bv, br = np.array(res["BHT v4 nodes, alone"]), np.array(res["Brotli -q11, alone"])
    gs = np.array(res["GSM 7-bit (real SMS)"])
    out.append("")
    out.append(f"Message by message, BHT v4 vs Brotli: BHT smaller {np.mean(bv < br):.0%}, tie {np.mean(bv == br):.0%}, "
               f"Brotli smaller {np.mean(bv > br):.0%}")
    out.append(f"Message by message, BHT v4 vs GSM 7-bit: BHT smaller {np.mean(bv < gs):.0%}, tie {np.mean(bv == gs):.0%}, "
               f"GSM smaller {np.mean(bv > gs):.0%}")
    by_len = []
    L = np.array(res["UTF-8"])
    for lo, hi in ((0, 30), (30, 80), (80, 160), (160, 10 ** 6)):
        sel = (L >= lo) & (L < hi)
        if sel.any():
            row = f"  {lo:>3d}-{hi if hi < 10 ** 6 else '':<4} chars ({sel.sum():4d} msgs):"
            for k in ("GSM 7-bit (real SMS)", "Brotli -q11, alone", "BHT v4 nodes, alone",
                      "zstd + 16 KB dictionary", "BHT stream + profile"):
                row += f"  {k.split(',')[0].split(' (')[0]} {np.array(res[k])[sel].mean():.1f}"
            by_len.append(row)
    out.append("\nAverage bytes by message length:")
    out += by_len

    # predictions
    c = {k: sum(v) for k, v in res.items()}
    q1 = c["BHT v4 nodes, alone"] < c["deflate, alone"] and c["BHT v4 nodes, alone"] < c["zstd -19, alone"]
    rel = c["BHT v4 nodes, alone"] / c["Brotli -q11, alone"]
    q3 = c["BHT v4 nodes, alone"] > 0.9 * c["GSM 7-bit (real SMS)"]
    q4 = c["BHT stream + profile"] < c["zstd + 16 KB dictionary"]
    out += ["", "PREDICTIONS",
            f"Q1 BHT v4 beats deflate and zstd per message: {'PASS' if q1 else 'FAIL'}",
            f"Q2 BHT v4 vs Brotli is close: BHT is {rel:.2f}x Brotli's size "
            f"({'close, within 15%' if abs(rel - 1) <= 0.15 else 'NOT close'})",
            f"Q3 BHT v4 not much better than GSM 7-bit (within 10%): {'PASS' if q3 else 'FAIL'} "
            f"(BHT {c['BHT v4 nodes, alone'] / c['GSM 7-bit (real SMS)']:.2f}x GSM)",
            f"Q4 BHT stream + profile beats zstd + dictionary: {'PASS' if q4 else 'FAIL'} "
            f"({c['BHT stream + profile'] / c['zstd + 16 KB dictionary']:.2f}x)"]
    text = "\n".join(out)
    print(text)
    Path("bht_sms_results.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
