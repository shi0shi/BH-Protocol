#!/usr/bin/env python3
"""check_viewer.py - is the browser viewer's decoder (bhi_decoder.js) bit-for-bit the same as Python's? (Oct 22, 2026)

Makes test .bhi files (every mode, including today's screen mode), decodes each one with Python (bhi2.py) and with
the JavaScript decoder (run by Node.js), and compares every pixel and every "known" flag. Also decodes the example
files in ../examples. Needs Node.js (https://nodejs.org) for the JavaScript side.
Run: python viewer/check_viewer.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import bhi2  # noqa: E402

NODE_SCRIPT = r"""
const fs = require("fs"), path = require("path"), BHI = require(process.argv[2]), dir = process.argv[3];
const out = {};
process.argv.slice(4).forEach((f, n) => {
  try {
    const r = BHI.decode(new Uint8Array(fs.readFileSync(f)), []);
    fs.writeFileSync(path.join(dir, n + ".rec"), Buffer.from(r.rec.buffer, r.rec.byteOffset, r.rec.byteLength));
    fs.writeFileSync(path.join(dir, n + ".known"), Buffer.from(r.known.buffer, r.known.byteOffset, r.known.byteLength));
    out[f] = { ok: true, w: r.width, h: r.height, c: r.channels };
  } catch (e) { out[f] = { ok: false, err: String(e.message || e) }; }
});
console.log(JSON.stringify(out));
"""


def cases(tmp):
    ti = os.path.join(ROOT, "..", "testimgs")
    code = np.array(Image.open(os.path.join(ti, "screens", "code_dark.png")).convert("RGB"))[:320, :480]
    doc = np.array(Image.open(os.path.join(ti, "screens", "document.png")).convert("RGB"))[:320, :480]
    app = np.array(Image.open(os.path.join(ti, "screens", "app_viewer.png")).convert("RGB"))[:400, :640]
    cat = np.array(Image.open(os.path.join(ti, "cat.png")).convert("RGB"))
    grey = np.ascontiguousarray(doc[..., 1])
    made = []

    def add(name, img, damage=None, **kw):
        blob, rec, info = bhi2.encode(img, **kw)
        if damage == "strip":                    # break one STRP chunk's check
            i = blob.find(b"STRP", len(blob) // 2); blob = blob[:i + 10] + bytes([blob[i + 10] ^ 0x5A]) + blob[i + 11:]
        p = os.path.join(tmp, name + ".bhi"); open(p, "wb").write(blob)
        made.append((name, p, info))
    add("screen_code_exact", code, X=0)
    add("screen_code_x8", code, X=8)
    add("screen_doc_exact", doc, X=0)
    add("screen_doc_x4_strips", doc, X=4, strips=64)
    add("screen_doc_x8_strip_damaged", doc, X=8, strips=64, damage="strip")
    add("screen_app_x8", app, X=8)
    add("screen_grey_exact", grey, X=0)
    add("screen_grey_x6", grey, X=6)
    add("blocks_forced_cat_x8", cat, X=8, base="blocks")
    add("photo_cat_x8", cat, X=8)
    add("photo_cat_exact", cat, X=0)
    add("photo_cat_x16_survive", cat, X=16, strips=64, levels_split=True)
    return made


def main():
    node = shutil.which("node")
    tmp = tempfile.mkdtemp()
    made = cases(tmp)
    ex = os.path.join(ROOT, "examples")
    for f in sorted(os.listdir(ex)):
        if f.endswith(".bhi"):
            made.append(("example " + f, os.path.join(ex, f), None))
    smp = os.path.join(HERE, "sample_cat_x16_grain.bhi")
    if os.path.exists(smp):
        made.append(("viewer sample", smp, None))
    if not node:
        print("Node.js not found: only the Python side was run. Install Node.js to compare."); return 1
    js = os.path.join(tmp, "run.js"); open(js, "w").write(NODE_SCRIPT)
    r = subprocess.run([node, js, os.path.join(HERE, "bhi_decoder.js"), tmp] + [p for _, p, _ in made], capture_output=True, text=True)
    res = json.loads(r.stdout.strip().splitlines()[-1])
    bad = 0
    for n, (name, p, info) in enumerate(made):
        px, known, inf = bhi2.decode(open(p, "rb").read(), [os.path.join(ROOT, "models")])
        j = res[p]
        if not j["ok"]:
            print(f"  FAIL  {name}: JavaScript refused: {j['err']}"); bad += 1; continue
        jr = np.frombuffer(open(os.path.join(tmp, f"{n}.rec"), "rb").read(), np.uint8)
        jk = np.frombuffer(open(os.path.join(tmp, f"{n}.known"), "rb").read(), np.uint8)
        same = np.array_equal(jr, px.ravel()) and np.array_equal(jk, known.ravel())
        bad += not same
        tag = "" if info is None else f"  ({info['base_kind']}{info['block_size'] or ''}{' + match' if info['match'] else ''}, {os.path.getsize(p):,} B)"
        print(f"  {'PASS' if same else 'FAIL'}  {name}{tag}" + ("" if (known == 1).all() else f"  [{int((known == 0).sum())} pixels grey, {int((known == 2).sum())} shown within a stated bound]"))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL SAME' if not bad else f'{bad} DIFFERENT'}: {len(made)} files, Python vs JavaScript, every pixel")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
