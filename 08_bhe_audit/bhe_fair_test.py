#!/usr/bin/env python3
"""
bhe_fair_test.py - BH against CBOR, MessagePack, Protobuf and plain varints, FAIRLY (Nov 14, 2026).

The old comparison (baseline_comparison.py, 74% smaller than CBOR) let BH use its shared dictionary
but made CBOR carry every word as a text string. Here every format gets what BH gets:
  - the SAME shared schema (both sides know the command list, the argument order, the channel list)
  - the SAME integers (command number, arguments offset by their minimum; signed stay signed)
  - the SAME tricks (for telemetry: the same prediction, the same keyframe every 10, sparse updates)
  - the SAME frame around the body (counter + CRC), so only the body is compared
  - the most-used commands get the smallest numbers, so CBOR / MessagePack get 1-byte IDs

Part A: commands (BHE). The reference codec bhe_ref.py in its three argument modes, every packet
        decoded back and checked.
Part B: telemetry (BHO). The REAL encoder from the Uno demo (bh_uno_sender.py), every packet decoded
        back by the Uno's OWN C decoder (bh_mini.h, compiled here with 8 channels) and checked.

Run: python3 bhe_fair_test.py [out_dir]       (needs gcc for the C check; about 1 minute)
"""
import math
import os
import random
import struct
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "02_prototypes_and_tests", "bh_uno"))
import bh_formats as F          # noqa: E402
import bhe_ref as B             # noqa: E402
import bh_uno_sender as U       # noqa: E402   (the real Uno demo sender)


def deflate_dict(train_bytes):
    zd = train_bytes[-32768:]

    def f(b):
        c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_DEFAULT_STRATEGY, zd)
        out = c.compress(b) + c.flush()
        d = zlib.decompressobj(-15, zd)
        assert d.decompress(out) == b
        return out
    return f


def table(rows, ref_name):
    ref = dict(rows)[ref_name]
    lines = [f"  {"format":<72}{'bytes/packet':>13}{'   vs ' + ref_name.split(' (')[0]}"]
    for name, tot in rows:
        lines.append(f"  {name:<72}{tot:>13.2f}{100 * (tot / ref - 1):>+15.1f}%")
    return lines


# ====================================================================== PART A: commands
def pure_slots(pk):
    """The smallest a 5-bit-slot format can be here: only entry + argument slots (v5), padded at the end;
    the frame gives the length like it does for CBOR / varints. A 0 where a command would start = the end
    (entry 0 does not exist). Decoded back and checked."""
    slots = []
    for cid, vals in pk:
        slots += list(B.BY_ID[cid][1])
        B._encode_nums(slots, cid, B.norm(cid, vals), "v5")
    slots += [0] * (-len(slots) % 3)
    it, back = iter(slots), []
    for e in it:
        if e == 0:
            break
        addr = (B.PAGE, next(it)) if e == B.PAGE else (e,)
        cid = B.BY_ADDR[addr]
        vals = []
        for (n, lo, hi), sg in zip(B.BY_ID[cid][2], B._signed_args(cid)):
            z = B.get_num(it, "v5")
            v = B._unzz(z) if sg else z
            vals.append(v + lo if lo >= 0 else v)
        back.append((cid, vals))
    assert back == pk
    return bytes(2 * (len(slots) // 3))


def cmd_formats(pk, mode_train):
    """pk: [(cid, [values])] -> {format: body bytes}"""
    nums = [(cid, B.norm(cid, v)) for cid, v in pk]
    signed = {cid: B._signed_args(cid) for cid, _ in pk}
    flat = []
    for cid, n in nums:
        flat += [cid] + n
    zz_flat = []
    for cid, n in nums:
        zz_flat += [cid] + [F.zz(x) if s else x for x, s in zip(n, signed[cid])]
    named = [{"cmd": B.BY_ID[cid][0], **{a[0]: x for a, x in zip(B.BY_ID[cid][2], v)}} for cid, v in pk]
    out = {
        "JSON with names (what most IoT/web systems send)": F.json_bytes(named),
        "JSON, numbers only": F.json_bytes([[cid] + n for cid, n in nums]),
        "CBOR, nested [[cmd, args], ...]": F.cbor([[cid] + n for cid, n in nums]),
        "CBOR, flat sequence (schema knows the arity)": b"".join(F.cbor(x) for x in flat),
        "MessagePack, flat sequence": b"".join(F.msgpack(x) for x in flat),
        "Protobuf (Google lib), nested messages": F.pb_cmdpkt([(cid, [F.zz(x) if s else x for x, s in zip(n, signed[cid])]) for cid, n in nums]),
        "Protobuf (Google lib), one packed list": F.pb_flat(zz_flat),
        "plain byte varints (LEB128 + zigzag)": b"".join(F.leb128(x) for x in zz_flat),
    }
    body = B.encode_stream(pk, "v5")
    assert B.decode_stream(body, "v5") == pk
    out["BHE option: one continuous slot stream (v5, no padding)"] = body
    out["5-bit slots, nothing else (no TILDE, no count; frame gives the length)"] = pure_slots(pk)
    for m, label in (("spec", "BHE as written in v7 (exponent slot + envelopes)"),
                     ("ue", "BHE + Uno number slots (ue)"), ("v5", "BHE + 5-bit varint slots (v5)")):
        body = B.encode(pk, m)
        assert B.decode(body, m) == pk, "BHE round trip failed"
        out[label] = body
    if mode_train is not None:
        out["deflate + shared dictionary, on the CBOR flat sequence"] = mode_train(out["CBOR, flat sequence (schema knows the arity)"])
    return out


def part_a(lines, n=20000):
    lines += ["PART A - COMMANDS (BHE). 20,000 command packets per mix, 1-8 commands each (55% have one).",
              "Same commands and same numbers for every format. Body bytes only (every format then gets the same",
              "counter + CRC frame: +4 bytes). Every BHE packet was decoded back and matched; every Protobuf packet",
              "was parsed back by Google's library; CBOR/MessagePack encoders match the official test vectors.", ""]
    summary = {}
    for mix, about in (("ops", "a mission-ops day: acks, heartbeats, valves, fans, schedules"),
                       ("switches", "switches and small IDs only (small numbers)"),
                       ("bignum", "big numbers: acks, clocks, schedules, fan speeds")):
        train = B.traffic(2000, mix, seed=99)
        tb = b"".join(b"".join(F.cbor(x) for x in sum(([c] + B.norm(c, v) for c, v in p), [])) for p in train)
        dd = deflate_dict(tb)
        tot = {}
        pkts = B.traffic(n, mix, seed=1)
        ncmd = sum(len(p) for p in pkts)
        for p in pkts:
            for k, v in cmd_formats(p, dd).items():
                tot[k] = tot.get(k, 0) + len(v)
        rows = [(k, v / n) for k, v in tot.items()]
        lines.append(f"--- mix '{mix}': {about} ({ncmd / n:.2f} commands per packet)")
        lines += table(rows, "CBOR, flat sequence (schema knows the arity)")
        lines.append("")
        summary[mix] = dict(rows)
    return summary


# ====================================================================== PART B: telemetry
CH = ["O2 (0.1 %)", "CO2 (ppm)", "pressure (0.1 hPa)", "temp (0.1 C)", "humidity (0.1 %)",
      "battery (mV)", "current (mA)", "pump (rpm)"]


def telemetry(seconds, noise, seed):
    """Synthetic habitat telemetry at 1 Hz, whole-number sensor units, with an O2 leak at 30-40 min."""
    rnd = random.Random(seed)
    g = lambda s: rnd.gauss(0, s * noise)
    co2 = 800.0
    hum = 450.0
    out = []
    for t in range(seconds):
        o2 = 209 - (max(0, min(t, 2400) - 1800) / 10 if t >= 1800 else 0) + (min(t - 2400, 600) / 10 if t > 2400 else 0)
        co2 += rnd.gauss(0, 1.5)
        hum += rnd.gauss(0, 0.3)
        pump = (t // 300) % 2
        vals = [o2 + g(0.7), co2 + g(2), 10132 + math.sin(t / 700) + g(0.6), 215 + 3 * math.sin(t / 900) + g(0.5),
                hum + g(1), 28000 - t / 10 - 40 * pump + g(3), 3000 + 400 * pump + g(15), 2400 * pump + (g(10) if pump else 0)]
        out.append([int(round(v)) for v in vals])
    return out


def _residuals(prev, vals):
    return [v - p for v, p in zip(vals, prev)]


def bytes_like_bh(vals, prev, key):
    """BH's exact algorithm (same skip + change code as the Uno sender), but every symbol is a whole byte
    varint instead of a 5-bit slot. Shows how much of BH's win comes from the 5-bit slots themselves."""
    out = b""
    if key:
        return b"".join(F.leb128(F.zz(v)) for v in vals)
    idx = 0
    for c, r in enumerate(_residuals(prev, vals)):
        if r:
            out += F.leb128(c - idx) + F.leb128(F.zz(r))
            idx = c + 1
    return out + F.leb128(len(vals) - idx)


def _ue_slots(vals):
    s = []
    for v in vals:
        B.put_num(s, F.zz(v), "ue")
    return s


def _ue_read(slots, n):
    it = iter(slots)
    return [B._unzz(B.get_num(it, "ue")) for _ in range(n)]


def bho_best(vals, prev, key):
    """OPTION, not on the Uno yet: BHO given the same free dense/sparse choice the other formats get.
    dense = every channel's change as a slot number (no skip slots); sparse = the Uno's skip code.
    Decoded back here (Python) and checked."""
    if key:
        slots = _ue_slots(vals)
        assert _ue_read(slots, len(vals)) == vals
    else:
        res = _residuals(prev, vals)
        dense = _ue_slots(res)
        sparse, idx = [], 0
        for c, r in enumerate(res):
            if r:
                B.put_num(sparse, c - idx, "ue")
                B.put_num(sparse, F.zz(r), "ue")
                idx = c + 1
        B.put_num(sparse, len(vals) - idx, "ue")
        slots = min(dense, sparse, key=len)
        if slots is dense:
            assert _ue_read(dense, len(vals)) == res
        else:
            it, got, i = iter(sparse), [0] * len(vals), 0
            while True:
                k = B.get_num(it, "ue")
                if i + k == len(vals):
                    break
                got[i + k] = B._unzz(B.get_num(it, "ue"))
                i += k + 1
            assert got == res
    return 2 * ((len(slots) + 2) // 3)


def tel_formats(vals, prev, key):
    """Body bytes per format; keyframe flag is in the shared header for everyone (free)."""
    names = ["o2", "co2", "p", "t", "rh", "bat", "cur", "pump"]
    res = _residuals(prev, vals) if not key else None
    out = {"JSON with names, full values (typical)": F.json_bytes(dict(zip(names, vals))),
           "CBOR map {int: value}, full values": F.cbor(dict(enumerate(vals))),
           "CBOR array, full values": F.cbor(vals)}
    if key:
        same = {"CBOR, deltas (best of dense / sparse)": F.cbor(vals),
                "MessagePack, deltas (best of dense / sparse)": F.msgpack(vals),
                "Protobuf (Google lib), deltas (best of dense / sparse)": F.pb_flat([F.zz(v) for v in vals])}
    else:
        sparse = []
        for c, r in enumerate(res):
            if r:
                sparse += [c, r]
        same = {"CBOR, deltas (best of dense / sparse)": min(F.cbor(res), F.cbor(sparse), key=len),
                "MessagePack, deltas (best of dense / sparse)": min(F.msgpack(res), F.msgpack(sparse), key=len),
                "Protobuf (Google lib), deltas (best of dense / sparse)":
                    min(F.pb_flat([F.zz(r) for r in res]), F.pb_flat([x if i % 2 == 0 else F.zz(x) for i, x in enumerate(sparse)]), key=len)}
    out.update(same)
    if key:
        out["plain byte varints, deltas (best of dense / sparse)"] = b"".join(F.leb128(F.zz(v)) for v in vals)
    else:
        dense = b"".join(F.leb128(F.zz(r)) for r in res)
        sp = b"".join(F.leb128(c) + F.leb128(F.zz(r)) for c, r in enumerate(res) if r)
        out["plain byte varints, deltas (best of dense / sparse)"] = min(dense, sp, key=len)
    out["BH's own skip code, but in whole bytes (LEB128)"] = bytes_like_bh(vals, prev, key)
    return out


def part_b(lines, outdir):
    lines += ["PART B - TELEMETRY (BHO, the dialect running on the Uno). 8 channels, 1 packet per second, 1 hour,",
              "keyframe every 10 packets. SYNTHETIC habitat data (sensor noise of a few units, an O2 leak at",
              "30-40 min). Every format gets the same 'same as last second' prediction and the same keyframes; the",
              "deltas formats may pick dense or sparse per packet for free. BHO = the real Uno sender's packets (Nov 15 version),",
              "decoded back by the Uno's own C decoder (bh_mini.h with 8 channels): every value checked.", ""]
    exe = os.path.join(HERE, "c_check", "check_stream")
    subprocess.run([sys.executable, os.path.join(HERE, "c_check", "make_header.py")], check=True)   # always fresh
    subprocess.run(["gcc", "-O2", "-o", exe, os.path.join(HERE, "c_check", "check_stream.c")], check=True)
    summary = {}
    for noise, label in ((1.0, "normal sensor noise"), (3.0, "3x sensor noise (worst case for deltas)")):
        data = telemetry(3600, noise, seed=3)
        U.PREDICT = [0] * 8
        snd = U.Sender("v2")
        old_snd = U.Sender("v1")
        old_body = 0
        stream = bytearray()
        tot = {}
        bh_body = 0
        prev = None
        train = []
        for i, vals in enumerate(data):
            key = i % 10 == 0
            fr = snd.packet(vals, key)
            stream += fr
            bh_body += len(fr) - 5                               # minus sync + 2 header + 2 CRC
            old_body += len(old_snd.packet(vals, key)) - 5
            for k, v in tel_formats(vals, prev, key).items():
                tot[k] = tot.get(k, 0) + len(v)
            train.append(tel_formats(vals, prev, key)["CBOR, deltas (best of dense / sparse)"])
            prev = vals
        # deflate with a dictionary trained on a different hour
        other = telemetry(3600, noise, seed=4)
        tb, pv = b"", None
        for i, vals in enumerate(other):
            tb += tel_formats(vals, pv, i % 10 == 0)["CBOR, deltas (best of dense / sparse)"]
            pv = vals
        dd = deflate_dict(tb)
        tot["deflate + shared dictionary, on CBOR deltas"] = sum(len(dd(b)) for b in train)
        tot["BHO Oct 2026 Uno sender (sparse only)"] = old_body
        tot["BHO Nov 15 Uno sender (empty + dense/sparse)"] = bh_body
        # the Uno's C decoder must give back every value exactly
        path = os.path.join(outdir, "_stream.bin")
        with open(path, "wb") as f:
            f.write(stream)
        got = subprocess.run([exe, path], capture_output=True, text=True, check=True).stdout.split("\n")
        os.remove(path)
        back = [list(map(int, l.split())) for l in got if l and l != "HELD"]
        assert back == data, "Uno decoder gave different values"
        rows = [(k, v / len(data)) for k, v in tot.items()]
        lines.append(f"--- {label}: {len(data):,} packets; the Uno's C decoder gave back all {len(back):,} x 8 values exactly")
        lines += table(rows, "CBOR, deltas (best of dense / sparse)")
        lines.append("")
        summary[label] = dict(rows)
    return summary


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else HERE
    assert F.check_vectors(verbose=False), "a format failed its official test vectors"
    assert B.selftest(verbose=False), "bhe_ref self-test failed"
    lines = ["FAIR SIZE TEST: BH vs CBOR / MessagePack / Protobuf / plain varints (Nov 14, 2026)",
             "Negative % = smaller than the reference format (the fairest CBOR). Body bytes per packet.", ""]
    a = part_a(lines)
    b = part_b(lines, outdir)
    lines += ["NOTES",
              "- Commands use a made-up but realistic 30-command habitat library (bhe_ref.py). Telemetry is synthetic.",
              "  Real recorded data would be a stronger test (see README).",
              "- 'deflate + shared dictionary' works packet by packet (a lost packet doesn't break the next one).",
              "- BHE modes 'ue' and 'v5' use number slots; v7 itself only has the exponent slot and envelopes ('spec').",
              "  Which one BHE adopts is Shio's decision (README, C5)."]
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "bhe_fair_results.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)
    return a, b


if __name__ == "__main__":
    main()
