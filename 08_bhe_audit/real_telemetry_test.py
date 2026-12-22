#!/usr/bin/env python3
"""
real_telemetry_test.py - the fair telemetry test on REAL NASA data (Nov 14, 2026).

Data: SMAP_train.npy (NASA SMAP satellite telemetry, as packaged by the Time-Series-Library on Hugging Face,
from the Hundman et al. 2018 / Telemanom data set). 135,183 rows x 25 columns: column 0 is a sensor
reading, columns 1-24 are on/off command flags. NASA already scaled the sensor to -1..1, so it is turned
back into whole-number steps the way a chip's converter would give them: 12-bit and 16-bit, both tested.

Same rules as bhe_fair_test.py part B: every format gets the same 'same as last row' prediction, the
same keyframe every 10 rows, and (for the deltas formats) a free choice of dense or sparse per packet.
BHO = the real Uno sender; every packet decoded back by the Uno's own C decoder (built for 25 channels).
deflate's dictionary is trained on the first half of the data; every format is scored on the second half.

Run: python3 real_telemetry_test.py path/to/SMAP_train.npy [out_dir]
"""
import os
import subprocess
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "02_prototypes_and_tests", "bh_uno"))
import bh_formats as F          # noqa: E402
import bhe_ref as B             # noqa: E402
import bh_uno_sender as U       # noqa: E402
import bhe_fair_test as T       # noqa: E402


def build_decoder(nch):
    src = open(os.path.join(HERE, "..", "02_prototypes_and_tests", "bh_uno", "bh_uno", "bh_mini.h")).read()
    for old, new in [("#define BH_MAXN 8 ", "#define BH_MAXN 100 "), ("#define BH_NCH 2 ", f"#define BH_NCH {nch} "),
                     ("static const uint8_t BH_PREDICT[BH_NCH] = { 0, 1 };",
                      "static const uint8_t BH_PREDICT[BH_NCH] = { " + ", ".join(["0"] * nch) + " };"),
                     ("uint8_t buf[2 + 2 * BH_MAXN + 2];", "uint8_t buf[2 + 2 * BH_MAXN + 2];")]:
        assert old in src, old
        src = src.replace(old, new)
    d = os.path.join(HERE, "c_check")
    hdr = f"bh_mini{nch}ch.h"
    open(os.path.join(d, hdr), "w").write(src)
    exe = os.path.join(d, f"check_stream_{nch}")
    subprocess.run(["gcc", "-O2", f'-DBH_HDR="{hdr}"', "-o", exe, os.path.join(d, "check_stream.c")], check=True)
    return exe


def formats(vals, prev, key):
    out = {"JSON, full values (array)": F.json_bytes(vals)}
    if key:
        out["CBOR, deltas (best of dense / sparse)"] = F.cbor(vals)
        out["MessagePack, deltas (best of dense / sparse)"] = F.msgpack(vals)
        out["Protobuf (Google lib), deltas (best of dense / sparse)"] = F.pb_flat([F.zz(v) for v in vals])
        out["plain byte varints, deltas (best of dense / sparse)"] = b"".join(F.leb128(F.zz(v)) for v in vals)
        return out
    res = [v - p for v, p in zip(vals, prev)]
    sp = []
    for c, r in enumerate(res):
        if r:
            sp += [c, r]
    out["CBOR, deltas (best of dense / sparse)"] = min(F.cbor(res), F.cbor(sp), key=len)
    out["MessagePack, deltas (best of dense / sparse)"] = min(F.msgpack(res), F.msgpack(sp), key=len)
    out["Protobuf (Google lib), deltas (best of dense / sparse)"] = min(
        F.pb_flat([F.zz(r) for r in res]), F.pb_flat([x if i % 2 == 0 else F.zz(x) for i, x in enumerate(sp)]), key=len)
    out["plain byte varints, deltas (best of dense / sparse)"] = min(
        b"".join(F.leb128(F.zz(r)) for r in res),
        b"".join(F.leb128(c) + F.leb128(F.zz(r)) for c, r in enumerate(res) if r), key=len)
    return out


def main():
    path = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else HERE
    raw = np.load(path, allow_pickle=False)
    nch = raw.shape[1]
    half = len(raw) // 2
    lines = ["REAL NASA TELEMETRY: SMAP (Nov 14, 2026)",
             f"{len(raw):,} rows x {nch} channels (1 sensor + {nch - 1} on/off command flags). Scored on the second half "
             f"({len(raw) - half:,} packets); deflate's dictionary trained on the first half.",
             "Body bytes per packet; negative % = smaller than CBOR deltas. Every BHO packet decoded back by the Uno's C decoder.", ""]
    exe = build_decoder(nch)
    for bits in (12, 16):
        q = raw.copy()
        q[:, 0] = np.round((raw[:, 0] + 1) / 2 * (2 ** bits - 1))
        data = q.astype(np.int64).tolist()
        tot = {}
        U.PREDICT = [0] * nch
        snd = U.Sender("v2")
        old_snd = U.Sender("v1")
        old_bh = 0
        stream = bytearray()
        bh = 0
        train_cbor = b""
        prev = None
        for i, vals in enumerate(data):
            key = i % 10 == 0
            fr = snd.packet(vals, key)
            if i < half:
                old_snd.packet(vals, key)
            f = formats(vals, prev, key)
            if i < half:
                train_cbor += f["CBOR, deltas (best of dense / sparse)"]
            else:
                stream += fr
                bh += len(fr) - 5
                old_bh += len(old_snd.packet(vals, key)) - 5
                for k, v in f.items():
                    tot[k] = tot.get(k, 0) + len(v)
            prev = vals
        dd = T.deflate_dict(train_cbor)
        prev = None
        dz = 0
        for i, vals in enumerate(data):
            if i >= half:
                dz += len(dd(formats(vals, prev, i % 10 == 0)["CBOR, deltas (best of dense / sparse)"]))
            prev = vals
        tot["deflate + shared dictionary, on CBOR deltas"] = dz
        tot["BHO Oct 2026 Uno sender (sparse only)"] = old_bh
        tot["BHO Nov 15 Uno sender (empty + dense/sparse)"] = bh
        # the Uno's decoder must give back every value (the stream starts mid-data, so it waits for a keyframe)
        p = os.path.join(outdir, "_real.bin")
        open(p, "wb").write(stream)
        got = subprocess.run([exe, p], capture_output=True, text=True, check=True).stdout.split("\n")
        os.remove(p)
        back = [list(map(int, l.split())) for l in got if l and l != "HELD"]
        first_key = (half + 9) // 10 * 10
        assert back == data[first_key:], "Uno decoder disagrees"
        n = len(data) - half
        rows = [(k, v / n) for k, v in tot.items()]
        lines.append(f"--- sensor as {bits}-bit steps (Uno decoder gave back all {len(back):,} x {nch} values exactly)")
        lines += T.table(rows, "CBOR, deltas (best of dense / sparse)")
        lines.append("")
    lines += ["NOTES",
              "- 24 of the 25 channels are on/off flags that rarely change: the sparse case, where skip codes shine.",
              "- Only one real sensor channel. A rig with many sensors (SKAB, MSL) would test the dense case.",
              "- Source: Hundman et al. 2018 (KDD) SMAP data, Time-Series-Library packaging (Hugging Face)."]
    txt = "\n".join(lines)
    open(os.path.join(outdir, "real_telemetry_results.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
