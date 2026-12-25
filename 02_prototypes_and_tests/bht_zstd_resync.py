#!/usr/bin/env python3
"""
bht_zstd_resync.py - BHT vs zstd (the modern compressor), and BHT's freeze-and-resync rule.

PART 1  Size, one message per log line. Lines 1-1000 of each log are "history" (used to learn a
        BHT profile or train a zstd dictionary); lines 1001-2000 are the new session.
          zstd, each message alone        no memory between messages (survives any loss)
          zstd + trained dictionary       same, but both sides preload a dictionary
          zstd stream                     one context for the whole connection, flushed per message
          zstd stream + dictionary
          deflate stream (WebSocket permessage-deflate, minus its 4-byte trailer per message)
          BHT stream (cold), BHT stream + profile
        zstd through the Python "zstandard" package, level 19, no checksum/dict-ID.

PART 2  Freeze and resync. BHT (like any stream compressor) remembers earlier messages, so a lost
        message knocks the receiver out of step. Link: 5% of messages lost, 3% corrupted.
          no rule      the receiver keeps decoding with the wrong memory
          the rule     each message carries a 1-byte sequence number + 2-byte CRC; on a gap the
                       receiver freezes (shows nothing), asks, and the sender's next message is a
                       RESET (both sides go back to the shared profile)
          resend rule  if the receiver can talk back: ask for just the missing message; hold later
                       ones until it arrives; memories stay in step, nothing is lost
Run: python3 bht_zstd_resync.py
"""
import copy
import zlib

import numpy as np
import zstandard

from bht_logs import BHT
from bhg_v3_photo import Coder

# Needs: python -m pip install zstandard
LEVEL = 19

def cctx(dictionary=None):
    d = zstandard.ZstdCompressionDict(dictionary) if dictionary else None
    return zstandard.ZstdCompressor(level=LEVEL, dict_data=d, write_checksum=False,
                                    write_content_size=False, write_dict_id=False)

def train(samples, size):
    return zstandard.train_dictionary(size, samples).as_bytes()

def zstd_each(msgs, dictionary=None):
    c = cctx(dictionary)
    return sum(len(c.compress(m)) for m in msgs)

def zstd_stream(msgs, dictionary=None, check=True):
    enc = cctx(dictionary).compressobj()
    d = zstandard.ZstdCompressionDict(dictionary) if dictionary else None
    dec = zstandard.ZstdDecompressor(dict_data=d).decompressobj()
    total = 0
    for m in msgs:
        out = enc.compress(m) + enc.flush(zstandard.COMPRESSOBJ_FLUSH_BLOCK)   # flush per message
        total += len(out)
        if check:
            assert dec.decompress(out) == m, "zstd stream round trip failed"
    return total

def deflate_stream(msgs):
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return sum(len(c.compress(m) + c.flush(zlib.Z_SYNC_FLUSH)) - 4 for m in msgs)

def bht_session(lines, profile=None):
    st = copy.deepcopy(profile) if profile else BHT()
    total = 0
    for ln in lines:
        c = Coder()
        st.line(c, ln)
        total += len(c.finish())
    return total

def load(name):
    return open(f"logs/{name}_2k.log", "rb").read().decode("latin-1").split("\n")[:2000]

# ---------------------------------------------------------------------------
def part1():
    print("=== PART 1: bytes for lines 1001-2000, one message per line (history = lines 1-1000) ===\n")
    print(f"{'log':<8}{'raw':>9}{'zstd each':>11}{'+dict':>9}{'zstd strm':>11}{'+dict':>9}{'deflate':>9}"
          f"{'BHT':>9}{'BHT+prof':>10}{'BHT+prof vs best zstd':>24}")
    for name in ("Linux", "Apache", "HDFS", "OpenSSH"):
        lines = load(name)
        hist, sess = lines[:1000], lines[1000:]
        hm = [l.encode("latin-1") for l in hist]
        sm = [l.encode("latin-1") for l in sess]
        best_dict = min((train(hm, s) for s in (4096, 16384, 65536)), key=lambda d: zstd_stream(sm, d, False))
        prof = BHT()
        for l in hist:
            c = Coder()
            prof.line(c, l)
            c.finish()
        row = [sum(map(len, sm)), zstd_each(sm), zstd_each(sm, best_dict), zstd_stream(sm), zstd_stream(sm, best_dict),
               deflate_stream(sm), bht_session(sess), bht_session(sess, prof)]
        best_z = min(row[1:5])
        print(f"{name:<8}" + "".join(f"{v:>9,}" if i != 3 else f"{v:>11,}" for i, v in enumerate(row[:1] + row[1:2]))
              .replace(f"{row[1]:>9,}", f"{row[1]:>11,}", 1)
              + f"{row[2]:>9,}{row[3]:>11,}{row[4]:>9,}{row[5]:>9,}{row[6]:>9,}{row[7]:>10,}"
              + f"{row[7] / best_z:>23.2f}x", flush=True)
    print(f"\n(bytes; the zstd dictionary was trained on lines 1-1000, best of 4/16/64 KB; the BHT profile was"
          f" learned from the same lines)")

# ---------------------------------------------------------------------------
def part2():
    import binascii
    print("\n=== PART 2: freeze and resync (Linux log, 2,000 messages, 5% lost + 3% corrupted) ===\n")
    lines = load("Linux")
    prof = BHT()
    fate = np.random.default_rng(9).random(len(lines))

    # no rule: receiver decodes everything that arrives, with whatever memory it has
    snd, rcv = BHT(), BHT()
    wrong = shown = 0
    for i, ln in enumerate(lines):
        c = Coder()
        snd.line(c, ln)
        m = c.finish()
        if fate[i] < 0.05:
            continue
        if fate[i] < 0.08:
            b = bytearray(m); b[len(b) // 2] ^= 0x10; m = bytes(b)
        try:
            got = rcv.line(Coder(np.unpackbits(np.frombuffer(m, np.uint8))))
        except Exception:
            got = None
        shown += 1
        wrong += got != ln
    print(f"  no rule:   {shown} lines shown, WRONG LINES SHOWN {wrong} ({wrong / shown * 100:.0f}%)")

    # the rule
    snd, rcv = copy.deepcopy(prof), copy.deepcopy(prof)
    reset_next, frozen, seq_expect = False, False, 0
    wrong = shown = held = total = 0
    for i, ln in enumerate(lines):
        reset = reset_next
        if reset:
            snd = copy.deepcopy(prof)
            reset_next = False
        c = Coder()
        snd.line(c, ln)
        payload = c.finish()
        head = bytes([(0x80 if reset else 0) | (i & 127)])
        pkt = head + payload
        pkt += binascii.crc_hqx(pkt, 0xFFFF).to_bytes(2, "big")
        total += len(pkt)
        if fate[i] < 0.05:
            continue                                           # lost: the receiver notices at the next one
        if fate[i] < 0.08:
            b = bytearray(pkt); b[len(b) // 2] ^= 0x10; pkt = bytes(b)
        ok = binascii.crc_hqx(pkt[:-2], 0xFFFF) == int.from_bytes(pkt[-2:], "big")
        if not ok:
            frozen, reset_next = True, True                    # bad message: freeze and ask
            held += 1
            continue
        is_reset, seq = pkt[0] >> 7, pkt[0] & 127
        if is_reset:
            rcv, frozen = copy.deepcopy(prof), False
        elif seq != seq_expect or frozen:
            frozen, reset_next = True, True                    # gap: freeze and ask
        seq_expect = (seq + 1) & 127
        if frozen:
            held += 1
            continue
        got = rcv.line(Coder(np.unpackbits(np.frombuffer(pkt[1:-2], np.uint8))))
        shown += 1
        wrong += got != ln
    clean = sum(len(m) + 3 for m in encode_session(lines, prof))
    print(f"  the rule:  {shown} lines shown, WRONG LINES SHOWN {wrong}; {held} lines held back while frozen "
          f"(to be re-requested); bytes {total:,} vs {clean:,} on a perfect link ({total / clean:.2f}x)")

def part2_resend():
    """Better rule when the receiver can talk back: ask for the missing message again (the sender keeps
    the last 128). The receiver holds later messages until the gap is filled, then decodes in order,
    so both memories stay in step and nothing is lost."""
    import binascii
    lines = load("Linux")
    prof = BHT()
    fate = np.random.default_rng(9).random(len(lines))
    rng = np.random.default_rng(10)
    snd, rcv = copy.deepcopy(prof), copy.deepcopy(prof)
    sent = {}                                                  # seq -> packet (sender keeps recent ones)
    waiting = {}                                               # receiver: arrived but not yet decodable
    want, total, resent, wrong, shown, delays = 0, 0, 0, 0, 0, []
    asked = {}
    for i, ln in enumerate(lines + [None] * 40):              # extra ticks to finish resends
        if ln is not None:
            c = Coder()
            snd.line(c, ln)
            pkt = bytes([i & 127]) + c.finish()
            pkt += binascii.crc_hqx(pkt, 0xFFFF).to_bytes(2, "big")
            sent[i] = pkt
            total += len(pkt)
            arrivals = [(i, pkt, fate[i])]
        else:
            arrivals = []
        for k in [k for k, t in asked.items() if t == i]:    # resend what was asked for last tick
            arrivals.append((k, sent[k], rng.random()))
            total += len(sent[k])
            resent += 1
            del asked[k]
        for k, pkt, f in arrivals:
            if f < 0.05:
                continue
            if f < 0.08:
                b = bytearray(pkt); b[len(b) // 2] ^= 0x10; pkt = bytes(b)
            if binascii.crc_hqx(pkt[:-2], 0xFFFF) != int.from_bytes(pkt[-2:], "big"):
                continue
            if k >= want:
                waiting[k] = pkt
        while want in waiting:                                 # decode in order
            got = rcv.line(Coder(np.unpackbits(np.frombuffer(waiting.pop(want)[1:-2], np.uint8))))
            shown += 1
            wrong += got != lines[want]
            delays.append(i - want)
            want += 1
        for k in range(want, min(i + 1, len(lines))):          # ask for anything missing
            if k not in waiting and k not in asked:
                asked[k] = i + 1
    clean = sum(len(m) + 3 for m in encode_session(lines, prof))
    print(f"  resend rule: {shown} of {len(lines)} lines shown, WRONG LINES SHOWN {wrong}, none lost; "
          f"{resent} messages re-sent; bytes {total:,} ({total / clean:.2f}x a perfect link); "
          f"{np.mean(np.array(delays) > 0) * 100:.0f}% of lines waited, longest wait {max(delays)} messages")

def encode_session(lines, prof):
    st, out = copy.deepcopy(prof), []
    for ln in lines:
        c = Coder()
        st.line(c, ln)
        out.append(c.finish())
    return out

if __name__ == "__main__":
    import sys
    if "2" not in sys.argv[1:]:
        part1()
    part2()
    part2_resend()
