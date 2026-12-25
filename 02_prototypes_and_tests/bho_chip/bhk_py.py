"""BHK v2 for the sender side (Python): key derivation, seal, ChaCha20 (RFC 8439)."""
import hashlib
import struct

def derive(master):
    return (hashlib.blake2s(b"BHK2 mac", key=master, digest_size=32).digest(),
            hashlib.blake2s(b"BHK2 enc", key=master, digest_size=32).digest())

def tag(kmac, panel, counter, pkt, taglen=4):
    return hashlib.blake2s(b"BHK2" + bytes([panel]) + counter.to_bytes(6, "big") + pkt,
                           key=kmac, digest_size=taglen).digest()

def nonce(panel, counter):
    return bytes([panel]) + bytes(5) + counter.to_bytes(6, "big")

def _rotl(v, n):
    return ((v << n) | (v >> (32 - n))) & 0xFFFFFFFF

def chacha20(key, non, block, data):
    out = bytearray(data)
    const = (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)
    k = struct.unpack("<8I", key)
    n = struct.unpack("<3I", non)
    for pos in range(0, len(data), 64):
        st = list(const) + list(k) + [block & 0xFFFFFFFF] + list(n)
        x = st[:]
        for _ in range(10):
            for a, b, c, d in ((0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
                               (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)):
                x[a] = (x[a] + x[b]) & 0xFFFFFFFF; x[d] = _rotl(x[d] ^ x[a], 16)
                x[c] = (x[c] + x[d]) & 0xFFFFFFFF; x[b] = _rotl(x[b] ^ x[c], 12)
                x[a] = (x[a] + x[b]) & 0xFFFFFFFF; x[d] = _rotl(x[d] ^ x[a], 8)
                x[c] = (x[c] + x[d]) & 0xFFFFFFFF; x[b] = _rotl(x[b] ^ x[c], 7)
        ks = struct.pack("<16I", *[(x[i] + st[i]) & 0xFFFFFFFF for i in range(16)])
        for i in range(min(64, len(data) - pos)):
            out[pos + i] ^= ks[i]
        block += 1
    return bytes(out)
