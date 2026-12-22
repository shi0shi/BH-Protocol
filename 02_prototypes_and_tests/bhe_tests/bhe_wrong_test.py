#!/usr/bin/env python3
"""
bhe_wrong_test.py - BHE commands over a noisy link: is self-correction enough, or is the never-wrong
rule still needed? (Oct 19, 2026)

Shio's question: BHE already has self-correction (the Light / Standard error-correction profiles),
so maybe it is never wrong anyway. And an executable can't be "a range": a command is right or wrong.
So for BHE the never-wrong rule means: never EXECUTE a command you can't prove is the one sent.

Packet: a counter node + 4 command nodes (STACK nodes, 3 different primitives each) = 5 nodes, 10 bytes.
Every way below is a real working coder (not an estimate):
  none            execute whatever arrives
  Light           spec profile, +50%: every node in extended Hamming (SEC-DED, 22 bits in 3 bytes).
                  Fixes 1 flipped bit per node, spots 2. Spotted-but-unfixable packets are dropped.
                  + the free rule check (no repeated primitive in a node, STACK bit = 0).
  Standard        spec profile, +100%: Light + a 1-byte prime checksum per node (node mod 251).
                  Dropped if any node fails it.
  never-wrong     CRC-16 on the packet + counter; a failed check = ask again (resend), never execute
  Light + NW      Light coding AND the CRC-16 (the CRC itself Hamming-coded); resend only when the
                  Hamming can't fix it or the CRC fails
  seal + NW       BHK-style 4-byte seal instead of the CRC (BLAKE2s), resend on failure
Self-correction-only ways never ask again (fire and forget): what they drop is lost.

Links: random bit flips at 1 in 10,000 / 1,000 / 100 bits, and a bursty link (2% of packets hit by a
burst ~12 bits long, half the bits in it flipped, plus 1 in 10,000 elsewhere). 5% of packets lost whole.
Run: python3 -I bhe_wrong_test.py [out_dir]
"""
import binascii
import hashlib
import os
import sys

import numpy as np

N_PK, NODES, LOSS = 100_000, 5, 0.05
rng = np.random.default_rng(2026)

# ---------- extended Hamming SEC-DED for 16 data bits: 22-bit codeword in a 24-bit (3-byte) slot
DATA_POS = [p for p in range(1, 22) if p & (p - 1)]          # 16 non-power-of-two positions
assert len(DATA_POS) == 16
PMASK = [sum(1 << p for p in range(1, 22) if p & (1 << i)) for i in range(5)]


def popc(x):
    x = x.astype(np.uint32)
    c = np.zeros(x.shape, np.uint32)
    while np.any(x):
        c += x & 1
        x = x >> 1
    return c


def ham_enc(d):
    d = d.astype(np.uint32)
    cw = np.zeros(d.shape, np.uint32)
    for i, p in enumerate(DATA_POS):
        cw |= ((d >> i) & 1) << p
    for i in range(5):
        cw |= (popc(cw & PMASK[i]) & 1) << (1 << i)
    cw |= popc(cw) & 1                                         # overall parity in bit 0
    return cw


def ham_dec(cw):
    cw = cw.astype(np.uint32) & 0x3FFFFF
    syn = np.zeros(cw.shape, np.uint32)
    for i in range(5):
        syn |= (popc(cw & PMASK[i]) & 1) << i
    par = popc(cw) & 1
    single = par == 1
    fixable = single & (syn < 22)
    cw = np.where(fixable, cw ^ (np.uint32(1) << np.minimum(syn, 31)), cw)
    bad = ((syn != 0) & (par == 0)) | (single & (syn >= 22))   # 2 flips spotted (or impossible syndrome)
    d = np.zeros(cw.shape, np.uint32)
    for i, p in enumerate(DATA_POS):
        d |= ((cw >> p) & 1) << i
    return d, bad


def rule_ok(nodes):
    """Free check: command nodes are STACK (bit 15 = 0) with no repeated primitive."""
    a, b, c = (nodes >> 10) & 31, (nodes >> 5) & 31, nodes & 31
    dup = ((a == b) & (a > 0)) | ((a == c) & (a > 0)) | ((b == c) & (b > 0))
    return ((nodes >> 15) == 0) & ~dup


# ---------- the commands
def make_packets(n):
    cmds = np.zeros((n, 4), np.uint32)
    for j in range(4):
        trip = np.stack([rng.permutation(np.arange(1, 32))[:3] for _ in range(n)])
        cmds[:, j] = (trip[:, 0] << 10) | (trip[:, 1] << 5) | trip[:, 2]
    ctr = (np.arange(n) & 0xFFFF).astype(np.uint32)
    return np.c_[ctr, cmds]


def to_bytes(nodes):                                           # nodes (n, k) 16-bit -> (n, 2k) bytes
    return np.stack([(nodes >> 8) & 255, nodes & 255], -1).reshape(len(nodes), -1).astype(np.uint8)


def from_bytes(b):
    b = b.astype(np.uint32).reshape(len(b), -1, 2)
    return (b[:, :, 0] << 8) | b[:, :, 1]


# ---------- the link: flip bits in a (n, bits) packet
def flips(n, nbits, link):
    if link[0] == "random":
        return rng.random((n, nbits)) < link[1]
    m = rng.random((n, nbits)) < 1e-4
    hit = np.nonzero(rng.random(n) < 0.02)[0]
    for i in hit:
        L = int(rng.geometric(1 / 12))
        s = int(rng.integers(0, nbits))
        e = min(nbits, s + L)
        m[i, s:e] ^= rng.random(e - s) < 0.5
    return m


def bits_of(byts):
    return np.unpackbits(byts, axis=1).astype(bool)


def bytes_of(bits):
    return np.packbits(bits.astype(np.uint8), axis=1)


# ---------- each way: send(pk) -> wire bytes; recv(wire) -> (nodes, status) status 0 ok, 1 dropped/ask again
def crc_rows(b):
    return np.array([binascii.crc_hqx(bytes(r), 0xFFFF) for r in b], np.uint32)


def seal_rows(b):
    return np.array([int.from_bytes(hashlib.blake2s(bytes(r), key=b"bh-key", digest_size=4).digest(), "big")
                     for r in b], np.uint64)


def ham_bytes(nodes):
    cw = ham_enc(nodes)
    return np.stack([(cw >> 16) & 255, (cw >> 8) & 255, cw & 255], -1).reshape(len(nodes), -1).astype(np.uint8)


def ham_unbytes(b, k):
    b = b.astype(np.uint32).reshape(len(b), k, 3)
    return ham_dec((b[:, :, 0] << 16) | (b[:, :, 1] << 8) | b[:, :, 2])


WAYS = {}


def way(name, nw):
    def deco(f):
        WAYS[name] = (f, nw)
        return f
    return deco


@way("none (execute whatever arrives)", False)
def w_none(pk, link):
    b = to_bytes(pk)
    rx = bytes_of(bits_of(b) ^ flips(len(b), b.shape[1] * 8, link))
    return from_bytes(rx), np.zeros(len(pk), bool), b.shape[1]


@way("Light: Hamming per node (+50%)", False)
def w_light(pk, link):
    b = ham_bytes(pk)
    rx = bytes_of(bits_of(b) ^ flips(len(b), b.shape[1] * 8, link))
    d, bad = ham_unbytes(rx, NODES)
    drop = bad.any(1) | ~rule_ok(d[:, 1:]).all(1)
    return d, drop, b.shape[1]


@way("Standard: Hamming + prime checksum (+100%)", False)
def w_std(pk, link):
    hb = ham_bytes(pk).reshape(len(pk), NODES, 3)
    ck = (pk % 251).astype(np.uint8)[:, :, None]
    b = np.concatenate([hb, ck], 2).reshape(len(pk), -1)
    rx = bytes_of(bits_of(b) ^ flips(len(b), b.shape[1] * 8, link)).reshape(len(pk), NODES, 4)
    d, bad = ham_unbytes(rx[:, :, :3].reshape(len(pk), -1), NODES)
    drop = bad.any(1) | ~rule_ok(d[:, 1:]).all(1) | ((d % 251) != rx[:, :, 3]).any(1)
    return d, drop, b.shape[1]


@way("never-wrong: CRC-16 + counter, resend", True)
def w_nw(pk, link):
    b = to_bytes(pk)
    c = crc_rows(b)
    b = np.c_[b, (c >> 8) & 255, c & 255].astype(np.uint8)
    rx = bytes_of(bits_of(b) ^ flips(len(b), b.shape[1] * 8, link))
    d = from_bytes(rx[:, :-2])
    fail = crc_rows(rx[:, :-2]) != ((rx[:, -2].astype(np.uint32) << 8) | rx[:, -1])
    return d, fail, b.shape[1]


@way("Light + never-wrong (Hamming + CRC-16, resend)", True)
def w_lnw(pk, link):
    c = crc_rows(to_bytes(pk))
    b = ham_bytes(np.c_[pk, c])
    rx = bytes_of(bits_of(b) ^ flips(len(b), b.shape[1] * 8, link))
    d, bad = ham_unbytes(rx, NODES + 1)
    fail = bad.any(1) | (crc_rows(to_bytes(d[:, :NODES])) != d[:, NODES])
    return d[:, :NODES], fail, b.shape[1]


@way("seal + never-wrong (4-byte BLAKE2s seal, resend)", True)
def w_seal(pk, link):
    b = to_bytes(pk)
    s = seal_rows(b)
    b = np.c_[b, *[((s >> (8 * i)) & 255) for i in (3, 2, 1, 0)]].astype(np.uint8)
    rx = bytes_of(bits_of(b) ^ flips(len(b), b.shape[1] * 8, link))
    got = sum(rx[:, -4 + i].astype(np.uint64) << np.uint64(8 * (3 - i)) for i in range(4))
    fail = seal_rows(rx[:, :-4]) != got
    return from_bytes(rx[:, :-4]), fail, b.shape[1]


def run(fn, nw, link):
    pk = make_packets(N_PK)
    todo = np.arange(N_PK)
    wrong = lost = tries_total = 0
    resent = np.zeros(N_PK, int)
    size = None
    rounds = 0
    while len(todo):
        lost_now = rng.random(len(todo)) < LOSS
        d, fail, size = fn(pk[todo], link)
        tries_total += len(todo)
        ok = ~fail & ~lost_now
        wrong += int((d[ok, 1:] != pk[todo][ok, 1:]).any(1).sum())
        if not nw:                                             # fire and forget: dropped or lost = gone
            lost += int((~ok).sum())
            break
        again = todo[~ok]
        resent[again] += 1
        todo = again
        rounds += 1
        if rounds > 60:
            lost += len(todo)
            break
    return dict(wrong=wrong, lost=lost, bytes=size * tries_total / N_PK, size=size,
                resend_pct=100 * (resent > 0).mean(), maxr=int(resent.max()))


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    # self-check the Hamming coder
    x = rng.integers(0, 65536, 20000).astype(np.uint32)
    cw = ham_enc(x)
    one = cw ^ (np.uint32(1) << rng.integers(0, 22, len(x)).astype(np.uint32))
    d, bad = ham_dec(one)
    assert (d == x).all() and not bad.any(), "1-bit fix failed"
    i, j = rng.integers(0, 22, len(x)), rng.integers(0, 22, len(x))
    keep = i != j
    two = cw ^ (np.uint32(1) << i.astype(np.uint32)) ^ (np.uint32(1) << j.astype(np.uint32))
    _, bad = ham_dec(two[keep])
    assert bad.all(), "2-bit spot failed"
    lines = ["BHE commands: self-correction vs the never-wrong rule",
             f"{N_PK:,} command packets per link (counter + 4 command nodes = 10 bytes), "
             f"{int(LOSS * 100)}% of packets lost whole. Hamming coder self-check: 20,000/20,000 single flips "
             "fixed, all double flips spotted.", ""]
    links = [("1 flip per 10,000 bits", ("random", 1e-4)), ("1 flip per 1,000 bits", ("random", 1e-3)),
             ("1 flip per 100 bits", ("random", 1e-2)), ("bursty (2% of packets hit by a burst)", ("burst",))]
    for lname, link in links:
        lines.append(f"=== Link: {lname} ===")
        lines.append(f"{'way':<52}{'bytes/pkt':>10}{'avg sent':>9}{'WRONG run':>11}{'lost':>8}{'resent':>8}{'max':>5}")
        for name, (fn, nw) in WAYS.items():
            r = run(fn, nw, link)
            lines.append(f"{name:<52}{r['size']:>10}{r['bytes']:>9.1f}{r['wrong']:>11}{100 * r['lost'] / N_PK:>7.2f}%"
                         f"{r['resend_pct'] if nw else 0:>7.1f}%{r['maxr'] if nw else 0:>5}")
            print(lines[-1], flush=True)
        lines.append("")
    lines += ["WRONG run = commands executed that were NOT the command sent (per 100,000).",
              "lost = commands never executed (self-correction ways can't ask again).",
              "resent = commands that needed at least one resend (each costs a round trip: "
              "~2.6 s to the Moon, ~6-44 min to Mars); max = most resends for one command.",
              "avg sent = bytes per command including resends."]
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "bhe_wrong_results.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
