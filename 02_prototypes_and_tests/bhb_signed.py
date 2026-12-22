#!/usr/bin/env python3
"""
bhb_signed.py - signed (sealed) BHB programs.

A BHB program is sent up once and then runs on the device. Earlier test (bhb.py): one random flipped
bit -> the safety checker caught 33%, and 50% of damaged programs RAN and did the wrong thing.

Now every program travels as:
  [program id: 1 byte][version: 2 bytes][program nodes][16-byte seal]
  seal = BLAKE2s(program key, "BHB-PROG" | device id | program id | version | nodes), 256-bit key
The device refuses a program if the seal is wrong, or if the version is not newer than the one it
already has (so an old, buggy program can't be replayed). Only then does the safety checker run.

Note: this is a shared-key seal (like the BHK packets). For programs, a true digital signature
(e.g. Ed25519) is better: devices could check programs but never create them.
Run: python3 bhb_signed.py
"""
import hashlib
import hmac
import random

import bhb

PROG_KEY = bytes(range(0x40, 0x60))          # 256-bit key (test key only)
DEVICE = 7

class Refused(Exception):
    pass

def seal_program(prog, prog_id, version, key=PROG_KEY):
    body = bytes([prog_id]) + version.to_bytes(2, "big") + bhb.to_bytes(prog)
    tag = hashlib.blake2s(b"BHB-PROG" + bytes([DEVICE]) + body, key=key, digest_size=16).digest()
    return body + tag

def load_program(blob, installed_version, key=PROG_KEY):
    """Returns (program nodes, version) or raises Refused."""
    if len(blob) < 3 + 16 or (len(blob) - 3 - 16) % 2:
        raise Refused("wrong length")
    body, tag = blob[:-16], blob[-16:]
    want = hashlib.blake2s(b"BHB-PROG" + bytes([DEVICE]) + body, key=key, digest_size=16).digest()
    if not hmac.compare_digest(tag, want):              # constant-time compare
        raise Refused("bad seal")
    version = int.from_bytes(body[1:3], "big")
    if version <= installed_version:
        raise Refused(f"version {version} is not newer than {installed_version}")
    prog = [int.from_bytes(body[i:i + 2], "big") for i in range(3, len(body), 2)]
    bhb.check(prog)                                          # safety checker still runs
    return prog, version

def main():
    prog = bhb.compile_bhb(bhb.DEMO)
    blob = seal_program(prog, prog_id=1, version=5)
    print(f"Life-support program: {len(prog) * 2} bytes of nodes + 19 bytes (id, version, 16-byte seal) "
          f"= {len(blob)} bytes\n")
    got, v = load_program(blob, installed_version=4)
    vm, frames = bhb.run(got, 8)
    print(f"genuine program, version 5: accepted, runs ({sum(len(f[0]) for f in frames if f)} shapes drawn in 8 ticks)")

    for label, b, inst in (("same program again (replay)", blob, 5),
                           ("older version 3 (rollback)", seal_program(prog, 1, 3), 5)):
        try:
            load_program(b, inst)
            print(f"{label}: ACCEPTED  <-- problem")
        except Refused as e:
            print(f"{label}: refused ({e})")

    fake = bytearray(blob)
    fake[3:-16] = bhb.to_bytes(bhb.compile_bhb("loop { shownum 14 24 210 plane 2\nwait 1 }"))[: len(blob) - 19].ljust(len(blob) - 19, b"\0")
    try:
        load_program(bytes(fake), 4)
        print("attacker's program (shows a fake 21.0% oxygen): ACCEPTED  <-- problem")
    except Refused as e:
        print(f"attacker's program (shows a fake 21.0% oxygen): refused ({e})")

    rng = random.Random(1)
    _, base = bhb.run(prog, 12)
    res = {"refused": 0, "ran, but did something different": 0, "ran the same": 0}
    for _ in range(2000):
        b = bytearray(blob)
        k = rng.randrange(len(b) * 8)
        b[k // 8] ^= 1 << (k % 8)
        try:
            p, _ = load_program(bytes(b), 4)
            _, fr = bhb.run(p, 12)
            res["ran the same" if fr == base else "ran, but did something different"] += 1
        except (Refused, bhb.Rejected):
            res["refused"] += 1
    print("\nOne random bit flipped in the sealed program (2,000 tries):")
    for k, v in res.items():
        print(f"  {k:<36}{v / 20:>6.1f}%")
    print("  (before seals: 32.9% refused, 49.9% ran but did something different, 17.2% no change)")

if __name__ == "__main__":
    main()
