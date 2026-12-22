#!/usr/bin/env python3
"""Can Light + never-wrong drop the resend? Compares resend vs no resend vs 'shotgun' (send every packet twice, no resend).
Uses the codecs in bhe_wrong_test.py. Run: python3 -I shotgun_test.py <folder with bhe_wrong_test.py>"""
import sys
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import numpy as np
import bhe_wrong_test as T

N = T.N_PK
links = [("1/10,000 bits", ("random", 1e-4)), ("1/1,000 bits", ("random", 1e-3)),
         ("1/100 bits", ("random", 1e-2)), ("bursty", ("burst",))]
fn = T.WAYS["Light + never-wrong (Hamming + CRC-16, resend)"][0]
print(f"{'link':<15}{'way':<34}{'bytes/cmd':>10}{'wrong':>7}{'lost':>8}")
for lname, link in links:
    pk = T.make_packets(N)
    rows = []
    # one try, no resend
    lost1 = T.rng.random(N) < T.LOSS
    d, fail, size = fn(pk, link)
    ok = ~fail & ~lost1
    rows.append(("check, NO resend (drop)", size, int((d[ok, 1:] != pk[ok, 1:]).any(1).sum()), 100 * (~ok).mean()))
    # shotgun: second copy
    lost2 = T.rng.random(N) < T.LOSS
    d2, fail2, _ = fn(pk, link)
    ok2 = ~fail2 & ~lost2
    use2 = ~ok & ok2
    got = ok | ok2
    wrong = int((d[ok, 1:] != pk[ok, 1:]).any(1).sum() + (d2[use2, 1:] != pk[use2, 1:]).any(1).sum())
    rows.append(("check + shotgun x2, no resend", 2 * size, wrong, 100 * (~got).mean()))
    r = T.run(fn, True, link)
    rows.append(("check + resend (proposed)", r["bytes"], r["wrong"], 100 * r["lost"] / N))
    for name, b, w, l in rows:
        print(f"{lname:<15}{name:<34}{b:>10.1f}{w:>7}{l:>7.2f}%")
