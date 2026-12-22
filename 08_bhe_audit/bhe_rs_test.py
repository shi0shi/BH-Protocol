#!/usr/bin/env python3
"""
bhe_rs_test.py - Reed-Solomon for BHE, measured (Nov 14, 2026). "Profile Maximum" was only an
estimate until now; this puts a REAL Reed-Solomon coder (bh_rs.py, checked against a real QR code)
into the SAME test as the Oct 19 Hamming / prime-checksum / CRC / seal results (bhe_wrong_test.py):
same packets (counter + 4 command nodes = 10 bytes), same four noisy links, 5% of packets lost whole.

Part 1 - two-way link (the receiver can ask again):
  every way from Oct 19 again (same harness, so the numbers line up), plus:
  RS-4 alone          4 RS bytes: fixes any 2 damaged bytes; no check, no resend (fire and forget)
  RS-4 + CRC + resend RS fixes what it can, then the CRC-16 must agree, else ask again
  RS-6 + CRC + resend fixes 3 bytes; same size (18 B) as today's default "Light + never-wrong"
  RS-4 + seal + resend
  Profile Maximum     as written in the whitepaper: Hamming per node + prime checksum + RS (no resend)

Part 2 - one-way link (nobody can ask again, e.g. a broadcast from a probe):
  every 4 command packets get extra "parity packets" made with Reed-Solomon ACROSS packets, so a
  packet that never arrived (or failed its CRC) can be rebuilt from the others.
  Compared with "shotgun" (send everything twice), the Oct 19 one-way fallback.

Run: python3 bhe_rs_test.py [out_dir]          (about 5-10 minutes; numpy only)
"""
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "02_prototypes_and_tests", "bhe_tests"))
import bh_rs                                   # noqa: E402
import bhe_wrong_test as W                     # noqa: E402  (the Oct 19 test: links, Hamming, CRC, seal)

EXP = np.array(bh_rs.EXP, np.int64)
LOG = np.array(bh_rs.LOG, np.int64)


# ------------------------------------------------------------------ fast (numpy) RS encode + check
def gmul_np(a, b_scalar_log):
    """a: int array; multiply every element by the field element whose log is b_scalar_log."""
    a = a.astype(np.int64)
    return np.where(a == 0, 0, EXP[(LOG[a] + b_scalar_log) % 255])


def rs_encode_np(msgs, nsym):
    """msgs: (n, k) uint8 -> (n, k + nsym) uint8, same bytes as bh_rs.encode row by row."""
    gen = bh_rs.generator(nsym)
    glog = [bh_rs.LOG[g] for g in gen[1:]]
    n, k = msgs.shape
    rem = np.zeros((n, nsym), np.int64)
    for i in range(k):
        fb = msgs[:, i].astype(np.int64) ^ rem[:, 0]
        rem = np.concatenate([rem[:, 1:], np.zeros((n, 1), np.int64)], 1)
        for j in range(nsym):
            rem[:, j] ^= gmul_np(fb, glog[j])
    return np.concatenate([msgs.astype(np.uint8), rem.astype(np.uint8)], 1)


def rs_syndrome_zero_np(cw, nsym):
    """True for rows that are a valid codeword (no damage RS can see)."""
    n, L = cw.shape
    ok = np.ones(n, bool)
    for j in range(nsym):
        s = np.zeros(n, np.int64)
        for i in range(L):
            s ^= gmul_np(cw[:, i], (j * (L - 1 - i)) % 255)
        ok &= s == 0
    return ok


def rs_decode_rows(cw, nsym):
    """Returns (fixed rows uint8 (n, L - nsym), refused bool (n,)). Python decode only for damaged rows."""
    n, L = cw.shape
    out = cw[:, :L - nsym].copy()
    refused = np.zeros(n, bool)
    for r in np.nonzero(~rs_syndrome_zero_np(cw, nsym))[0]:
        try:
            m, _ = bh_rs.decode(bytes(cw[r]), nsym)
            out[r] = np.frombuffer(m, np.uint8)
        except bh_rs.RSError:
            refused[r] = True
    return out, refused


def crc_cols(b):
    c = W.crc_rows(b)
    return np.c_[b, (c >> 8) & 255, c & 255].astype(np.uint8)


def crc_ok(b):
    return W.crc_rows(b[:, :-2]) == ((b[:, -2].astype(np.uint32) << 8) | b[:, -1])


def wire(b, link):
    return W.bytes_of(W.bits_of(b) ^ W.flips(len(b), b.shape[1] * 8, link))


# ------------------------------------------------------------------ the new ways
NEW = {}


def way(name, nw):
    def deco(f):
        NEW[name] = (f, nw)
        return f
    return deco


@way("RS-4 alone (fix 2 bytes, no check, no resend)", False)
def w_rs4(pk, link):
    b = rs_encode_np(W.to_bytes(pk), 4)
    d, refused = rs_decode_rows(wire(b, link), 4)
    return W.from_bytes(d), refused, b.shape[1]


def _rs_crc(pk, link, nsym):
    b = rs_encode_np(crc_cols(W.to_bytes(pk)), nsym)
    d, refused = rs_decode_rows(wire(b, link), nsym)
    return W.from_bytes(d[:, :-2]), refused | ~crc_ok(d), b.shape[1]


@way("RS-4 + CRC-16 + resend", True)
def w_rs4crc(pk, link):
    return _rs_crc(pk, link, 4)


@way("RS-6 + CRC-16 + resend (same 18 B as today's default)", True)
def w_rs6crc(pk, link):
    return _rs_crc(pk, link, 6)


@way("RS-4 + 4-byte seal + resend", True)
def w_rs4seal(pk, link):
    p = W.to_bytes(pk)
    s = W.seal_rows(p)
    sealed = np.c_[p, *[((s >> np.uint64(8 * i)) & np.uint64(255)) for i in (3, 2, 1, 0)]].astype(np.uint8)
    b = rs_encode_np(sealed, 4)
    d, refused = rs_decode_rows(wire(b, link), 4)
    got = sum(d[:, -4 + i].astype(np.uint64) << np.uint64(8 * (3 - i)) for i in range(4))
    bad = W.seal_rows(d[:, :-4]) != got
    return W.from_bytes(d[:, :-4]), refused | bad, b.shape[1]


@way("Profile Maximum as written (Hamming + prime + RS-4, no resend)", False)
def w_max(pk, link):
    hb = W.ham_bytes(pk).reshape(len(pk), W.NODES, 3)
    ck = (pk % 251).astype(np.uint8)[:, :, None]
    std = np.concatenate([hb, ck], 2).reshape(len(pk), -1)          # the Standard profile, 20 bytes
    b = rs_encode_np(std, 4)
    d, refused = rs_decode_rows(wire(b, link), 4)
    d = d.reshape(len(pk), W.NODES, 4)
    nodes, bad = W.ham_unbytes(d[:, :, :3].reshape(len(pk), -1), W.NODES)
    drop = refused | bad.any(1) | ~W.rule_ok(nodes[:, 1:]).all(1) | ((nodes % 251) != d[:, :, 3]).any(1)
    return nodes, drop, b.shape[1]


# ------------------------------------------------------------------ part 2: one-way link, RS across packets
def gilbert_elliott_loss(n, rng):
    """Bursty loss: good state 1% loss, bad state 80%; enters bad 2% of the time, stays ~4 packets."""
    lost = np.zeros(n, bool)
    bad = False
    u = rng.random((n, 2))
    for i in range(n):
        bad = (u[i, 0] < 0.75) if bad else (u[i, 0] < 0.02)
        lost[i] = u[i, 1] < (0.8 if bad else 0.01)
    return lost


def one_way(N, K, M, link, loss, rng, shotgun=False):
    """K data packets + M parity packets per group (RS(K+M, K) down each byte column, erasure decode).
    Every packet carries its own CRC-16: a failed CRC = treated as missing (never as data).
    Returns (wrong commands, lost commands, bytes sent per command)."""
    pk = W.make_packets(N)
    data = crc_cols(W.to_bytes(pk))                                 # (N, 12)
    G = N // K
    data = data[:G * K]
    pk = pk[:G * K]
    if shotgun:
        copies = [data, data]
        rx_ok = []
        for c in copies:
            lost = loss(len(c))
            rx = wire(c, link)
            rx_ok.append((rx, ~lost & crc_ok(rx)))
        (r1, o1), (r2, o2) = rx_ok
        got = np.where(o1[:, None], r1, r2)
        ok = o1 | o2
        wrong = int((W.from_bytes(got[ok, :-2])[:, 1:] != pk[ok, 1:]).any(1).sum())
        return wrong, int((~ok).sum()), 2 * data.shape[1]
    grp = data.reshape(G, K, -1)                                    # (G, K, 12)
    if M:
        cols = grp.transpose(0, 2, 1).reshape(-1, K)                # every byte column of every group
        par = rs_encode_np(cols, M)[:, K:].reshape(G, -1, M).transpose(0, 2, 1)   # (G, M, 12)
        par = np.concatenate([par, crc_cols(par.reshape(-1, par.shape[2])).reshape(G, M, -1)[:, :, -2:]], 2)
        sent = [grp.reshape(-1, grp.shape[2]), par.reshape(-1, par.shape[2])]
    else:
        sent = [grp.reshape(-1, grp.shape[2])]
    rx, ok = [], []
    for s in sent:
        lost = loss(len(s))
        r = wire(s, link)
        rx.append(r)
        ok.append(~lost & crc_ok(r))
    d_rx, d_ok = rx[0].reshape(G, K, -1), ok[0].reshape(G, K)
    out = d_rx.copy()
    have = d_ok.copy()
    if M:
        p_rx, p_ok = rx[1].reshape(G, M, -1)[:, :, :-2], ok[1].reshape(G, M)
        for g in np.nonzero(~d_ok.all(1))[0]:
            miss = [i for i in range(K) if not d_ok[g, i]] + [K + j for j in range(M) if not p_ok[g, j]]
            if len(miss) > M:
                continue                                            # too many gone: those commands are lost
            try:
                for col in range(d_rx.shape[2]):
                    cw = bytes(list(d_rx[g, :, col]) + list(p_rx[g, :, col]))
                    m, _ = bh_rs.decode(cw, M, miss)
                    out[g, :, col] = np.frombuffer(m, np.uint8)
            except bh_rs.RSError:                                   # a packet that passed its CRC was bad: give up
                out[g] = d_rx[g]
                continue
            have[g] = crc_ok(out[g])                                # rebuilt packets must pass their CRC too
    flat, have = out.reshape(-1, out.shape[2]), have.reshape(-1)
    wrong = int((W.from_bytes(flat[have, :-2])[:, 1:] != pk[have, 1:]).any(1).sum())
    per_cmd = (K * data.shape[1] + M * (data.shape[1] + 2)) / K
    return wrong, int((~have).sum()), per_cmd


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else HERE
    t0 = time.time()
    # check the fast encoder against the plain one
    rng = np.random.default_rng(5)
    msgs = rng.integers(0, 256, (300, 12)).astype(np.uint8)
    for nsym in (2, 4, 6):
        fast = rs_encode_np(msgs, nsym)
        slow = np.array([list(bh_rs.encode(bytes(r), nsym)) for r in msgs], np.uint8)
        assert (fast == slow).all(), "numpy RS encoder disagrees"
        assert rs_syndrome_zero_np(fast, nsym).all()
    ok, _ = bh_rs.selftest(trials=1000, verbose=False)
    assert ok, "bh_rs self-test failed"

    # same packets for every way (fairer than the Oct 19 run, which drew new ones each time)
    W.rng = np.random.default_rng(2026)
    cache = W.make_packets(W.N_PK)
    W.make_packets = lambda n: cache[:n].copy()

    keep_old = ["none (execute whatever arrives)", "Light: Hamming per node (+50%)",
                "Standard: Hamming + prime checksum (+100%)", "never-wrong: CRC-16 + counter, resend",
                "Light + never-wrong (Hamming + CRC-16, resend)", "seal + never-wrong (4-byte BLAKE2s seal, resend)"]
    ways = [(n, W.WAYS[n]) for n in keep_old] + list(NEW.items())
    links = [("1 flip per 10,000 bits", ("random", 1e-4)), ("1 flip per 1,000 bits", ("random", 1e-3)),
             ("1 flip per 100 bits", ("random", 1e-2)), ("bursty (2% of packets hit by a burst)", ("burst",))]
    lines = ["BHE commands with a REAL Reed-Solomon coder (bh_rs.py), next to the Oct 19 ways",
             f"{W.N_PK:,} command packets per link (counter + 4 command nodes = 10 bytes), the same packets for "
             f"every way; {int(W.LOSS * 100)}% of packets lost whole.",
             "bh_rs.py self-test passed (matches a real QR code; fixes every case it should).", "",
             "PART 1 - two-way link (the receiver can ask again)", ""]
    summary = {}
    for lname, link in links:
        lines.append(f"=== Link: {lname} ===")
        lines.append(f"{'way':<66}{'bytes/pkt':>10}{'avg sent':>9}{'WRONG run':>11}{'lost':>8}{'resent':>8}{'max':>5}")
        for name, (fn, nw) in ways:
            W.rng = np.random.default_rng(zlib.crc32(lname.encode()))   # same noise draw order per link
            r = W.run(fn, nw, link)
            summary[(lname, name)] = r
            lines.append(f"{name:<66}{r['size']:>10}{r['bytes']:>9.1f}{r['wrong']:>11}{100 * r['lost'] / W.N_PK:>7.2f}%"
                         f"{r['resend_pct'] if nw else 0:>7.1f}%{r['maxr'] if nw else 0:>5}")
            print(lines[-1], flush=True)
        lines.append("")
    lines += ["WRONG run = commands executed that were NOT the command sent (per 100,000).",
              "lost = commands never executed (fire-and-forget ways can't ask again).",
              "resent = commands that needed at least one resend (each costs a round trip: ~2.6 s to the Moon, "
              "~6-44 min to Mars); max = most resends for one command. avg sent = bytes per command incl. resends.", ""]

    # ---------------- part 2
    lines += ["PART 2 - one-way link (no resend possible). Every packet = 10 B + CRC-16 (12 B).",
              "RS(K+M, K) across packets: every 4 commands get M parity packets (also with a CRC); a lost packet",
              "or one that fails its CRC counts as missing, and up to M missing packets per group are rebuilt.",
              "The receiver waits for the whole group (4 + M packets) before running rebuilt commands.", ""]
    N1 = 40_000
    rng2 = np.random.default_rng(77)
    losses = [("5% lost (random)", lambda n: rng2.random(n) < 0.05),
              ("10% lost (random)", lambda n: rng2.random(n) < 0.10),
              ("20% lost (random)", lambda n: rng2.random(n) < 0.20),
              ("bursty loss (~6%, in runs of ~4)", lambda n: gilbert_elliott_loss(n, rng2))]
    plans = [("CRC only, drop what is missing", 0, False), ("shotgun: send everything twice", 0, True),
             ("RS across packets: 4 + 1 parity", 1, False), ("RS across packets: 4 + 2 parity", 2, False),
             ("RS across packets: 4 + 4 parity (same bytes as shotgun)", 4, False)]
    for lname, loss in losses:
        for linkname, link in [("1 flip / 1,000 bits", ("random", 1e-3))]:
            lines.append(f"=== {lname}, {linkname} ===")
            lines.append(f"{'way':<58}{'bytes/cmd':>10}{'WRONG run':>11}{'commands lost':>15}")
            for pname, M, shot in plans:
                W.rng = np.random.default_rng(31)
                wrong, lost, per = one_way(N1, 4, M, link, loss, W.rng, shotgun=shot)
                lines.append(f"{pname:<58}{per:>10.1f}{wrong:>11}{100 * lost / N1:>14.2f}%")
                print(lines[-1], flush=True)
            lines.append("")
    lines.append(f"({N1:,} commands per row.) Took {time.time() - t0:.0f} s.")
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "bhe_rs_results.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
