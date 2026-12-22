#!/usr/bin/env python3
"""Builds bhi_viewer.html from viewer_template.html + bhi_decoder.js + a sample .bhi (all in one file, no install)."""
import base64, os
HERE = os.path.dirname(os.path.abspath(__file__))
t = open(os.path.join(HERE, "viewer_template.html"), encoding="utf-8").read()
d = open(os.path.join(HERE, "bhi_decoder.js"), encoding="utf-8").read()
sample = "sample_cat_x16_grain.bhi"
b = base64.b64encode(open(os.path.join(HERE, sample), "rb").read()).decode()
out = t.replace("/*__DECODER__*/", d).replace("/*__SAMPLE__*/", b).replace("/*__SAMPLE_NAME__*/", sample)
open(os.path.join(HERE, "bhi_viewer.html"), "w", encoding="utf-8").write(out)
print("bhi_viewer.html:", len(out), "bytes")
