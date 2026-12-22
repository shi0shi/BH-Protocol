#!/usr/bin/env python3
"""
bhe_lean_test.py - the LEAN command packet (no TILDE, no count) vs the v5 stream and CBOR (Dec 15, 2026).
Same traffic mixes, same counter + CRC-16 frame for every format. Then the same damage tests as the fuzz test.
Run: python3 bhe_lean_test.py [out_dir]
"""
import binascii, os, random, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bh_formats as F
import bhe_ref as B

def flat_nums(pk):
    flat = []
    for cid, vals in pk:
        n = B.norm(cid, vals)
        flat += [cid] + [F.zz(x) if s else x for x, s in zip(n, B._signed_args(cid))]
    return flat

def sizes(pk):
    f = flat_nums(pk)
    return {
        "CBOR, flat sequence": len(b"".join(F.cbor(x) for x in f)),
        "plain byte varints": len(b"".join(F.leb128(x) for x in f)),
        "BHE v5 stream (current default)": len(B.encode(pk, "stream")),
        "BHE LEAN (no TILDE, no count)": len(B.encode(pk, "lean")),
        "BHE LEAN + 1-slot count": len(B.encode(pk, "leanc")),
    }

def flip(b, k, rnd):
    b = bytearray(b)
    for p in rnd.sample(range(len(b) * 8), k):
        b[p // 8] ^= 1 << (p % 8)
    return bytes(b)

def outcome(mode, body, truth):
    try:
        return "same" if B.decode(body, mode) == truth else "WRONG"
    except B.BHEReject:
        return "refused"

def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else HERE
    L = ["BHE LEAN MODE TEST (Dec 15, 2026): no TILDE, no batch count; library argument counts end each command.",
         "Every packet decoded back and compared. Body bytes per packet (+4 for the same counter + CRC frame on all).", ""]
    L.append("PART 1 - SIZE (20,000 packets per mix)")
    for mix in B.MIXES:
        pks = B.traffic(20_000, mix, seed=11)
        tot = {}
        for pk in pks:
            assert B.decode(B.encode(pk, "lean"), "lean") == pk and B.decode(B.encode(pk, "leanc"), "leanc") == pk
            for k, v in sizes(pk).items():
                tot[k] = tot.get(k, 0) + v
        ref = tot["CBOR, flat sequence"]
        L.append(f"  mix '{mix}'")
        for k, v in tot.items():
            L.append(f"    {k:<38}{v / len(pks):>7.2f} B   {100 * (v / ref - 1):>+6.1f}% vs CBOR")
    L.append("")
    pkts = B.traffic(30_000, "ops", seed=5)
    L.append("PART 2 - DAMAGE, NO CRC ('free check'): 30,000 'ops' packets, k bits flipped. WRONG = different valid commands.")
    for mode in ("stream", "lean", "leanc"):
        row = []
        for k in (1, 2, 3):
            r = random.Random(k)
            row.append(100 * sum(outcome(mode, flip(B.encode(p, mode), k, r), p) == "WRONG" for p in pkts) / len(pkts))
        L.append(f"  {mode:<8}" + "".join(f"{x:>8.1f}% wrong ({k} flip)" for k, x in zip((1, 2, 3), row)))
    L.append("")
    L.append("PART 3 - DAMAGE WITH THE COUNTER + CRC-16 FRAME (the way it would really be sent)")
    for mode in ("stream", "lean", "leanc"):
        for k in (1, 2, 3, 4, 8):
            r = random.Random(100 + k)
            wrong = refused = 0
            for i, p in enumerate(pkts):
                fr = flip(B.frame(i, B.encode(p, mode)), k, r)
                if binascii.crc_hqx(fr[:-2], 0xFFFF) != struct.unpack(">H", fr[-2:])[0]:
                    refused += 1
                    continue
                o = outcome(mode, fr[2:-2], p)
                if o != "refused" and (o == "WRONG" or struct.unpack(">H", fr[:2])[0] != (i & 0xFFFF)):
                    wrong += 1
            L.append(f"  {mode:<7}{k} bit(s) flipped: {refused:,} of {len(pkts):,} stopped by the CRC, WRONG run: {wrong}")
    N = 2_000_000
    for mode in ("stream", "lean", "leanc"):
        r = random.Random(9)
        pc = pb = 0
        for _ in range(N):
            fr = r.randbytes(r.randint(4, 16) * 2)
            if binascii.crc_hqx(fr[:-2], 0xFFFF) == (fr[-2] << 8 | fr[-1]):
                pc += 1
                try:
                    B.decode(fr[2:-2], mode); pb += 1
                except B.BHEReject:
                    pass
        L.append(f"  {mode:<7}{N:,} random frames: {pc} passed the CRC by luck; {pb} also passed the grammar -> would run")
    L.append("")
    L.append("PART 4 - CUT-OFF PACKETS (CRC recomputed, as if the sender sent a shorter packet): accepted as valid commands?")
    for mode in ("stream", "lean", "leanc"):
        acc = tot = 0
        for p in pkts:
            body = B.encode(p, mode)
            for cut in (1, 2, 3):
                if len(body) > 2 * cut:
                    tot += 1
                    try:
                        B.decode(body[:-2 * cut], mode); acc += 1
                    except B.BHEReject:
                        pass
        L.append(f"  {mode:<7}{acc:,} of {tot:,} cut packets accepted ({100 * acc / tot:.1f}%)")
    L.append("")
    L.append("PART 5 - JUNK: 300,000 random byte strings, crashes / accepted")
    r = random.Random(3)
    for mode in ("stream", "lean", "leanc"):
        crash = acc = 0
        r = random.Random(3)
        for _ in range(300_000):
            b = r.randbytes(r.randint(2, 24))
            try:
                B.decode(b, mode); acc += 1
            except B.BHEReject:
                pass
            except Exception:
                crash += 1
        L.append(f"  {mode:<7}crashes {crash}, accepted as commands {acc} ({100 * acc / 300_000:.2f}%)")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(outdir, "bhe_lean_results.txt"), "w").write(txt + "\n")

main()
