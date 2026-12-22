#!/usr/bin/env python3
"""
bhe_fuzz_test.py - attack the BHE decoders with junk and damage (Nov 14, 2026).

A decoder on a spacecraft reads bytes from a radio: anything can arrive. Four questions:

 F1  Junk: random bytes fed straight to the strict BHE decoder (bhe_ref.py). Does it ever crash
     (anything other than a clean "refused")? How often does pure junk look like valid commands?
 F2  The "free check": v7 says the grammar itself catches corruption for 0 extra bytes (IV.3). Flip 1-3
     bits in real packets with NO CRC: how often does a damaged packet still decode as DIFFERENT valid
     commands (= a wrong command would run)? Same test on CBOR and plain varints read with the same
     schema and range checks, so the free check is compared fairly.
 F3  The frame check on top: the same damage with the CRC-16 frame, and 2,000,000 random frames.
 F4  Cut-off packets: every packet cut short by 1-3 nodes. Is a shorter packet ever accepted?
 F5  The Uno's own C decoder (bh_mini.h) built with AddressSanitizer + UndefinedBehaviorSanitizer and fed
     5 MB of junk and 20,000 damaged real frames: any memory error, crash, or wrong accepted value?

Run: python3 bhe_fuzz_test.py [out_dir]     (about 2-4 minutes; gcc needed for F5)
"""
import binascii
import os
import random
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "02_prototypes_and_tests", "bh_uno"))
import bh_formats as F          # noqa: E402
import bhe_ref as B             # noqa: E402

MODES = [("spec", "BHE as written (v7)"), ("ue", "BHE + Uno number slots"), ("v5", "BHE + 5-bit varint slots"),
         ("stream", "BHE v5 stream (DEFAULT Nov 15)")]


# ------------------------------------------------------------------ schema readers for CBOR and varints
class Bad(Exception):
    pass


def cbor_ints(b):
    """Reads a CBOR sequence of integers only (what the flat command format contains)."""
    i, out = 0, []
    while i < len(b):
        ib = b[i]
        i += 1
        major, ai = ib >> 5, ib & 31
        if major > 1:
            raise Bad("not an integer")
        if ai < 24:
            v = ai
        elif ai <= 27:
            w = 1 << (ai - 24)
            if i + w > len(b):
                raise Bad("short")
            v = int.from_bytes(b[i:i + w], "big")
            i += w
            if (ai == 24 and v < 24) or (ai > 24 and v < (1 << (8 * (w // 2)))):
                raise Bad("not shortest form")
        else:
            raise Bad("bad length")
        out.append(v if major == 0 else -1 - v)
    return out


def leb_ints(b):
    i, out = 0, []
    while i < len(b):
        v = sh = 0
        while True:
            if i >= len(b):
                raise Bad("short")
            c = b[i]
            i += 1
            v |= (c & 127) << sh
            sh += 7
            if not c & 128:
                if sh > 7 and c == 0:
                    raise Bad("not shortest form")
                break
            if sh > 63:
                raise Bad("too long")
        out.append(v)
    return out


def schema_read(nums, zigzagged):
    """Turns a flat list of integers into commands using the shared library, with the same range checks."""
    it, out = iter(nums), []
    for cid in it:
        if cid not in B.BY_ID:
            raise Bad("unknown command")
        vals = []
        for (n, lo, hi), sg in zip(B.BY_ID[cid][2], B._signed_args(cid)):
            try:
                x = next(it)
            except StopIteration:
                raise Bad("arguments missing")
            if zigzagged and sg:
                x = B._unzz(x)
            v = x + lo if lo >= 0 else x
            if not lo <= v <= hi:
                raise Bad("argument out of range")
            vals.append(v)
        out.append((cid, vals))
    if not out:
        raise Bad("empty")
    return out


def enc_cbor(pk):
    return b"".join(F.cbor(x) for c, v in pk for x in [c] + B.norm(c, v))


def enc_leb(pk):
    return b"".join(F.leb128(x) for c, v in pk
                    for x in [c] + [F.zz(n) if s else n for n, s in zip(B.norm(c, v), B._signed_args(c))])


READERS = {
    "CBOR flat + schema + range checks": (enc_cbor, lambda b: schema_read(cbor_ints(b), False)),
    "plain varints + schema + range checks": (enc_leb, lambda b: schema_read(leb_ints(b), True)),
}
for m, label in MODES:
    READERS[label] = ((lambda m: lambda pk: B.encode(pk, m))(m), (lambda m: lambda b: B.decode(b, m))(m))


def flip(b, k, rnd):
    b = bytearray(b)
    for p in rnd.sample(range(len(b) * 8), k):
        b[p // 8] ^= 1 << (p % 8)
    return bytes(b)


def outcome(dec, body, truth):
    try:
        got = dec(body)
    except (B.BHEReject, Bad):
        return "refused"
    return "same" if got == truth else "WRONG"


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else HERE
    t0 = time.time()
    rnd = random.Random(2026)
    L = ["BHE DECODER FUZZ TEST (Nov 14, 2026; rerun Nov 15 with the new defaults)", ""]

    # ---------------- F1 junk
    L += ["F1 - 300,000 random byte strings (2-24 bytes) straight into each decoder (no CRC)",
          f"  {'decoder':<42}{'crashes':>9}{'refused':>10}{'accepted as commands':>23}{'slowest':>10}"]
    junk = [bytes(rnd.randrange(256) for _ in range(rnd.randint(2, 24))) for _ in range(300_000)]
    for name, (enc, dec) in READERS.items():
        crash = acc = 0
        slow = 0.0
        for b in junk:
            t = time.perf_counter()
            try:
                dec(b)
                acc += 1
            except (B.BHEReject, Bad):
                pass
            except Exception:
                crash += 1
            slow = max(slow, time.perf_counter() - t)
        L.append(f"  {name:<42}{crash:>9}{len(junk) - acc - crash:>10}{acc:>16} ({100 * acc / len(junk):.2f}%){slow * 1e6:>7.0f} us")
        print(L[-1], flush=True)
    L.append("")

    # ---------------- F2 free check
    pkts = B.traffic(30_000, "ops", seed=5)
    L += ["F2 - the 'free check': 30,000 real command packets ('ops' mix), 1 / 2 / 3 random bits flipped, NO CRC.",
          "  WRONG = the damaged packet still decoded as different valid commands (a wrong command would run).",
          f"  {'decoder':<42}{'1 flip: WRONG':>15}{'2 flips: WRONG':>16}{'3 flips: WRONG':>16}"]
    f2 = {}
    for name, (enc, dec) in READERS.items():
        row = []
        for k in (1, 2, 3):
            r2 = random.Random(k)
            wrong = sum(outcome(dec, flip(enc(p), k, r2), p) == "WRONG" for p in pkts)
            row.append(100 * wrong / len(pkts))
        f2[name] = row
        L.append(f"  {name:<42}" + "".join(f"{x:>14.1f}%" for x in row))
        print(L[-1], flush=True)
    L.append("")

    # ---------------- F3 with the CRC frame
    L += ["F3 - the same damage with the counter + CRC-16 frame (bhe_ref.frame), default 'stream' mode:"]
    for k in (1, 2, 3, 4, 8):
        r3 = random.Random(100 + k)
        wrong = refused = 0
        for i, p in enumerate(pkts):
            fr = flip(B.frame(i, B.encode(p, "stream")), k, r3)
            if binascii.crc_hqx(fr[:-2], 0xFFFF) != struct.unpack(">H", fr[-2:])[0]:
                refused += 1
                continue
            o = outcome(lambda b: B.decode(b, "stream"), fr[2:-2], p)
            if o != "refused" and (o == "WRONG" or struct.unpack(">H", fr[:2])[0] != (i & 0xFFFF)):
                wrong += 1
        L.append(f"  {k} bit(s) flipped: {refused:,} of {len(pkts):,} refused by the CRC, WRONG run: {wrong}")
        print(L[-1], flush=True)
    N = 2_000_000
    r4 = random.Random(9)
    passed_crc = passed_both = 0
    for _ in range(N):
        n = r4.randint(4, 16) * 2
        fr = r4.randbytes(n)
        if binascii.crc_hqx(fr[:-2], 0xFFFF) == (fr[-2] << 8 | fr[-1]):
            passed_crc += 1
            try:
                B.decode(fr[2:-2], "stream")
                passed_both += 1
            except B.BHEReject:
                pass
    L.append(f"  {N:,} random frames: {passed_crc} passed the CRC by luck (expected about {N / 65536:.0f}); "
             f"of those, {passed_both} also passed the grammar -> would run")
    L.append("  (A CRC stops accidents, not attackers: anyone can compute one. Against forged packets use the BHK seal.)")
    L.append("")

    # ---------------- F4 cut-off packets
    L += ["F4 - every packet cut short by 1, 2 or 3 nodes (CRC recomputed, as if the sender itself sent a short packet):"]
    for m, label in MODES:
        acc = tot = 0
        for p in pkts:
            body = B.encode(p, m)
            for cut in (1, 2, 3):
                if len(body) > 2 * cut:
                    tot += 1
                    try:
                        B.decode(body[:-2 * cut], m)
                        acc += 1
                    except B.BHEReject:
                        pass
        L.append(f"  {label:<30} {tot:,} cut packets, accepted as a (shorter) valid packet: {acc} ({100 * acc / tot:.2f}%)")
        print(L[-1], flush=True)
    L.append("")

    # ---------------- F5 the Uno's C decoder with sanitizers
    L += ["F5 - the Uno's own C decoder (bh_mini.h, 8 channels) built with -fsanitize=address,undefined:"]
    cdir = os.path.join(HERE, "c_check")
    exe = os.path.join(cdir, "check_stream_asan")
    subprocess.run([sys.executable, os.path.join(cdir, "make_header.py")], check=True)   # always fresh
    cc = subprocess.run(["gcc", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                         "-o", exe, os.path.join(cdir, "check_stream.c")], capture_output=True, text=True)
    if cc.returncode:
        L.append("  could not build with sanitizers: " + cc.stderr[:300])
    else:
        import bh_uno_sender as U
        import bhe_fair_test as T
        U.PREDICT = [0] * 8
        snd = U.Sender()
        data = T.telemetry(20000, 1.0, seed=8)
        frames = [snd.packet(v, i % 10 == 0) for i, v in enumerate(data)]
        r5 = random.Random(55)
        tests = {
            "5 MB of random bytes": r5.randbytes(5_000_000),
            "20,000 real frames, 15% of them with 1-8 bits flipped": b"".join(
                flip(f, r5.randint(1, 8), r5) if r5.random() < 0.15 else f for f in frames),
            "20,000 real frames with random bytes spliced in between": b"".join(f + r5.randbytes(r5.randint(0, 12)) for f in frames),
        }
        for name, blob in tests.items():
            path = os.path.join(outdir, "_fuzz.bin")
            with open(path, "wb") as fh:
                fh.write(blob)
            pr = subprocess.run([exe, path], capture_output=True, text=True, timeout=600)
            os.remove(path)
            sanit = "ERROR: AddressSanitizer" in pr.stderr or "runtime error" in pr.stderr
            acc = [l for l in pr.stdout.split("\n") if l and l != "HELD"]
            wrong = "-"
            if name.startswith("20,000"):
                truth = {tuple(v) for v in data}
                wrong = sum(tuple(map(int, l.split())) not in truth for l in acc)
            L.append(f"  {name:<56} exit {pr.returncode}, memory/UB errors: {'YES' if sanit else 'none'}, "
                     f"packets accepted {len(acc):,}, accepted with a value that was never sent: {wrong}")
            print(L[-1], flush=True)
            if sanit:
                L.append("    " + pr.stderr[:400].replace("\n", "\n    "))
    L.append("")
    L.append(f"Took {time.time() - t0:.0f} s.")
    txt = "\n".join(L)
    with open(os.path.join(outdir, "bhe_fuzz_results.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
