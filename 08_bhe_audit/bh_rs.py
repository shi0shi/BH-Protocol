#!/usr/bin/env python3
"""
bh_rs.py - a real Reed-Solomon coder for BH (Nov 14, 2026). Written from scratch, no library.

What it is: the same error-correcting code used by QR codes, CDs, Voyager and the CCSDS
deep-space standard. It works on whole bytes ("symbols"), not bits:
  - add `nsym` check bytes to a message
  - the receiver can then FIX up to nsym // 2 damaged bytes anywhere in the packet
  - or, if it already knows WHICH bytes are missing (an "erasure"), rebuild up to nsym of them
  - a damaged byte costs the same whether 1 bit or all 8 bits flipped (good against bursts)

Maths: Galois field GF(2^8) with the polynomial 0x11D and generator roots a^0 .. a^(nsym-1).
That is exactly the QR-code convention, so this file is checked against a real QR code's numbers
(the "HELLO WORLD" 1-M example) in selftest() below.

Decoding: syndromes -> Berlekamp-Massey (finds the error locator) -> Chien search (finds where)
-> Forney (finds what to fix). If the damage is beyond what the code can fix, decode() raises
RSError instead of guessing - but with too many errors RS can sometimes "fix" a packet into the
wrong one (miscorrection). That is why BH still puts a CRC or seal on top (never-wrong rule).

Run: python3 bh_rs.py      (runs the self-test)
"""
import random

PRIM = 0x11D
EXP = [0] * 512
LOG = [0] * 256
_x = 1
for _i in range(255):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= PRIM
for _i in range(255, 512):
    EXP[_i] = EXP[_i - 255]


class RSError(Exception):
    pass


def gmul(a, b):
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def gdiv(a, b):
    if b == 0:
        raise ZeroDivisionError
    if a == 0:
        return 0
    return EXP[(LOG[a] - LOG[b]) % 255]


def gpow(a, n):
    return EXP[(LOG[a] * n) % 255]


def ginv(a):
    return EXP[255 - LOG[a]]


# polynomials are lists of coefficients, highest power first
def pmul(p, q):
    r = [0] * (len(p) + len(q) - 1)
    for j, b in enumerate(q):
        if b:
            for i, a in enumerate(p):
                if a:
                    r[i + j] ^= EXP[LOG[a] + LOG[b]]
    return r


def padd(p, q):
    r = [0] * max(len(p), len(q))
    r[len(r) - len(p):] = p
    for i, b in enumerate(q):
        r[i + len(r) - len(q)] ^= b
    return r


def pscale(p, x):
    return [gmul(a, x) for a in p]


def peval(p, x):
    y = p[0]
    for c in p[1:]:
        y = gmul(y, x) ^ c
    return y


_GEN = {}


def generator(nsym):
    if nsym not in _GEN:
        g = [1]
        for i in range(nsym):
            g = pmul(g, [1, EXP[i]])
        _GEN[nsym] = g
    return _GEN[nsym]


def encode(msg, nsym):
    """msg: bytes (len + nsym <= 255). Returns msg + nsym check bytes."""
    msg = list(msg)
    if len(msg) + nsym > 255:
        raise ValueError("RS block too long (max 255 bytes)")
    gen = generator(nsym)
    rem = msg + [0] * nsym
    for i in range(len(msg)):
        c = rem[i]
        if c:
            lc = LOG[c]
            for j in range(1, len(gen)):
                if gen[j]:
                    rem[i + j] ^= EXP[lc + LOG[gen[j]]]
    return bytes(msg + rem[len(msg):])


def syndromes(cw, nsym):
    return [peval(list(cw), EXP[i]) for i in range(nsym)]


def _syndromes_padded(cw, nsym):
    # one leading 0, the textbook (Wikiversity "Reed-Solomon codes for coders") convention
    return [0] + [peval(cw, EXP[i]) for i in range(nsym)]


def _errata_locator(coef_pos):
    loc = [1]
    for cp in coef_pos:
        loc = pmul(loc, padd([1], [EXP[cp], 0]))
    return loc


def _correct_errata(cw, synd, err_pos):
    """Forney: fix the bytes at err_pos (positions from the start of cw)."""
    coef_pos = [len(cw) - 1 - p for p in err_pos]
    loc = _errata_locator(coef_pos)
    e = len(loc) - 1
    prod = pmul(synd[::-1], loc)
    omega = prod[len(prod) - (e + 1):]              # remainder mod x^(e+1)
    X = [EXP[cp] for cp in coef_pos]
    out = list(cw)
    for i, Xi in enumerate(X):
        Xi_inv = ginv(Xi)
        prime = 1
        for j, Xj in enumerate(X):
            if j != i:
                prime = gmul(prime, 1 ^ gmul(Xi_inv, Xj))
        if prime == 0:
            raise RSError("Forney: zero denominator")
        y = gmul(Xi, peval(omega, Xi_inv))          # fcr = 0 (QR convention)
        out[err_pos[i]] ^= gdiv(y, prime)
    return out


def _error_locator(fsynd, nsym, erase_count):
    err_loc, old_loc = [1], [1]
    for i in range(nsym - erase_count):
        delta = fsynd[i]
        for j in range(1, len(err_loc)):
            delta ^= gmul(err_loc[-(j + 1)], fsynd[i - j])
        old_loc = old_loc + [0]
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = pscale(old_loc, delta)
                old_loc = pscale(err_loc, ginv(delta))
                err_loc = new_loc
            err_loc = padd(err_loc, pscale(old_loc, delta))
    while len(err_loc) and err_loc[0] == 0:
        err_loc.pop(0)
    errs = len(err_loc) - 1
    if errs * 2 + erase_count > nsym:
        raise RSError("too many errors to fix")
    return err_loc


def _find_errors(err_loc, n):
    errs = len(err_loc) - 1
    rev = err_loc[::-1]
    pos = [n - 1 - i for i in range(n) if peval(rev, EXP[i]) == 0]
    if len(pos) != errs:
        raise RSError("could not find all error positions")
    return pos


def _forney_syndromes(synd, erase_pos, n):
    fsynd = list(synd[1:])
    for p in erase_pos:
        x = EXP[n - 1 - p]
        for j in range(len(fsynd) - 1):
            fsynd[j] = gmul(fsynd[j], x) ^ fsynd[j + 1]
    return fsynd


def decode(cw, nsym, erase_pos=None):
    """Returns (message bytes, number of bytes fixed). Raises RSError if it cannot fix it.
    erase_pos: positions the receiver already knows are bad (optional)."""
    cw = list(cw)
    n = len(cw)
    erase_pos = list(erase_pos or [])
    if len(erase_pos) > nsym:
        raise RSError("too many erasures")
    for p in erase_pos:
        cw[p] = 0
    synd = _syndromes_padded(cw, nsym)
    if max(synd) == 0:
        return bytes(cw[:n - nsym]), 0
    fsynd = _forney_syndromes(synd, erase_pos, n)
    err_loc = _error_locator(fsynd, nsym, len(erase_pos))
    err_pos = _find_errors(err_loc, n)
    if any(p in erase_pos for p in err_pos):
        raise RSError("error found on an erased position")
    fixed = _correct_errata(cw, synd, erase_pos + err_pos)
    if max(syndromes(fixed, nsym)) != 0:
        raise RSError("fix did not check out")
    return bytes(fixed[:n - nsym]), len(erase_pos) + len(err_pos)


# ----------------------------------------------------------------------------------- self-test
def selftest(trials=3000, seed=11, verbose=True):
    rnd = random.Random(seed)
    out = []

    # 1. a real QR code: "HELLO WORLD", version 1-M (16 data codewords, 10 error-correction codewords)
    qr_data = [32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17]
    qr_ec = [196, 35, 39, 119, 235, 215, 231, 226, 93, 23]
    got = list(encode(bytes(qr_data), 10)[16:])
    ok_qr = got == qr_ec
    out.append(("matches a real QR code's check bytes (HELLO WORLD 1-M)", ok_qr, f"got {got}"))

    stats = {}
    for nsym in (2, 4, 6, 8):
        t = nsym // 2
        good_fix = good_erase = 0
        over = {"refused": 0, "miscorrected": 0, "fixed by luck": 0}
        for _ in range(trials):
            k = rnd.randint(4, 40)
            msg = bytes(rnd.randrange(256) for _ in range(k))
            cw = bytearray(encode(msg, nsym))
            n = len(cw)
            # up to t random byte errors: must always be fixed
            bad = bytearray(cw)
            for p in rnd.sample(range(n), rnd.randint(1, t)):
                bad[p] ^= rnd.randrange(1, 256)
            try:
                m, _ = decode(bad, nsym)
                good_fix += m == msg
            except RSError:
                pass
            # up to nsym erasures (positions known): must always be rebuilt
            er = rnd.sample(range(n), rnd.randint(1, nsym))
            bad = bytearray(cw)
            for p in er:
                bad[p] = rnd.randrange(256)
            try:
                m, _ = decode(bad, nsym, er)
                good_erase += m == msg
            except RSError:
                pass
            # t + 1 errors: beyond the code. Should usually refuse; count how often it "fixes" wrongly
            bad = bytearray(cw)
            for p in rnd.sample(range(n), min(n, t + 1)):
                bad[p] ^= rnd.randrange(1, 256)
            try:
                m, _ = decode(bad, nsym)
                over["fixed by luck" if m == msg else "miscorrected"] += 1
            except RSError:
                over["refused"] += 1
        # mixed: e unknown bad bytes + f known-missing bytes with 2e + f <= nsym
        good_mix = 0
        for _ in range(trials // 3):
            msg = bytes(rnd.randrange(256) for _ in range(rnd.randint(4, 40)))
            cw = bytearray(encode(msg, nsym))
            e = rnd.randint(0, t)
            f = rnd.randint(0, nsym - 2 * e)
            pos = rnd.sample(range(len(cw)), e + f)
            bad = bytearray(cw)
            for p in pos:
                bad[p] ^= rnd.randrange(1, 256)
            try:
                m, _ = decode(bad, nsym, pos[e:])
                good_mix += m == msg
            except RSError:
                pass
        out.append((f"nsym={nsym}: mixed unknown + known-missing (2e+f <= {nsym})", good_mix == trials // 3,
                    f"{good_mix}/{trials // 3}"))
        stats[nsym] = (good_fix, good_erase, over)
        out.append((f"nsym={nsym}: fixes any {t} bad byte(s)", good_fix == trials, f"{good_fix}/{trials}"))
        out.append((f"nsym={nsym}: rebuilds any {nsym} known-missing byte(s)", good_erase == trials,
                    f"{good_erase}/{trials}"))
    if verbose:
        for name, ok, info in out:
            print(f"  {'PASS' if ok else 'FAIL'}  {name}  ({info})")
        print("  Beyond the limit (t+1 bad bytes), what RS does on its own:")
        for nsym, (_, _, over) in stats.items():
            tot = sum(over.values())
            print(f"    nsym={nsym}: refused {over['refused']}/{tot}, MISCORRECTED {over['miscorrected']}/{tot} "
                  f"({100 * over['miscorrected'] / tot:.1f}%)")
    return all(ok for _, ok, _ in out), stats


if __name__ == "__main__":
    ok, _ = selftest()
    print("ALL PASSED" if ok else "SOME FAILED")
