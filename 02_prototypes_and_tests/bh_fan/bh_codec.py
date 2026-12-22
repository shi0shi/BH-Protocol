"""Shared by laptop and phones. USE_BH must be the SAME on both.
False = plain 7-byte binary (no check). True = BH light: the BHO-style packet from
bh_uno/bh_mini.h (5-bit slots, keyframe every 10, CRC-16, "predicted = costs nothing")."""
import binascii, struct

USE_BH = False
FMT = "<IBH"
PREDICT = [1, 0, 0]   # channels: tick (keeps going), pwm (hold), rpm (hold)
KEY_EVERY = 10

def _ue(s, v):
    if v < 31:
        s.append(v); return
    s.append(31); v -= 31
    while True:
        s.append((v & 15) | (16 if v >> 4 else 0)); v >>= 4
        if not v: return

def _zz(v): return 2 * v if v >= 0 else -2 * v - 1
def _unzz(z): return -((z + 1) // 2) if z & 1 else z // 2

def _nodes(s):
    s = s + [0] * (-len(s) % 3)
    return b"".join(struct.pack(">H", s[i] << 10 | s[i+1] << 5 | s[i+2]) for i in range(0, len(s), 3))

class Encoder:
    def __init__(self):
        self.seq, self.n, self.last, self.prev = 0, 0, None, None

    def encode(self, rec):
        vals = [rec[0] // 100, rec[1], rec[2]]
        key, dense, s = self.n % KEY_EVERY == 0, False, []
        if key:
            for v in vals: _ue(s, _zz(v))
            self.prev = list(vals)
        else:
            res = [v - (2*l - p if m else l) for v, l, p, m in zip(vals, self.last, self.prev, PREDICT)]
            if any(res):
                idx = 0
                for c, r in enumerate(res):
                    if r:
                        _ue(s, c - idx); _ue(s, _zz(r)); idx = c + 1
                _ue(s, 3 - idx)
                d = []
                for r in res: _ue(d, _zz(r))
                if (len(d) + 2) // 3 < (len(s) + 2) // 3: s, dense = d, True
            self.prev = self.last
        self.last = vals
        body = _nodes(s)
        pkt = bytes([(128 if key else 0) | self.seq, (128 if dense else 0) | len(body) // 2]) + body
        self.seq, self.n = (self.seq + 1) & 127, self.n + 1
        return b"\xB7" + pkt + struct.pack(">H", binascii.crc_hqx(pkt, 0xFFFF))

class Decoder:
    def __init__(self):
        self.last = self.prev = self.seq = None

    def decode(self, data):
        if len(data) < 5 or data[0] != 0xB7: raise ValueError("bad frame")
        pkt = data[1:-2]
        if binascii.crc_hqx(pkt, 0xFFFF) != struct.unpack(">H", data[-2:])[0]: raise ValueError("bad CRC")
        key, seq, dense, n = pkt[0] >> 7, pkt[0] & 127, pkt[1] >> 7, pkt[1] & 127
        if len(pkt) != 2 + 2*n or (key and (dense or not n)): raise ValueError("bad header")
        slots = []
        for (w,) in struct.iter_unpack(">H", pkt[2:]):
            if w & 0x8000: raise ValueError("bad node")
            slots += [w >> 10 & 31, w >> 5 & 31, w & 31]
        it = iter(slots)
        def ue():
            v = next(it)
            if v < 31: return v
            r = sh = 0
            while True:
                c = next(it); r |= (c & 15) << sh; sh += 4
                if not c & 16: return 31 + r
                if sh > 28: raise ValueError("number too long")
        if key:
            vals = [_unzz(ue()) for _ in range(3)]
            self.prev = vals
        else:
            if self.last is None or seq != (self.seq + 1) & 127: raise ValueError("gap: wait for keyframe")
            vals = [2*l - p if m else l for l, p, m in zip(self.last, self.prev, PREDICT)]
            if dense:
                vals = [v + _unzz(ue()) for v in vals]
            elif n:
                idx = 0
                while True:
                    c = idx + ue()
                    if c == 3: break
                    if c > 3: raise ValueError("bad skip")
                    vals[c] += _unzz(ue()); idx = c + 1
            self.prev = self.last
        self.last, self.seq = vals, seq
        return vals[0] * 100, vals[1], vals[2]

_enc, _dec = Encoder(), Decoder()

def encode_bh(record):
    """(timestamp_ms, pwm_pct, rpm) -> bytes"""
    return _enc.encode(record) if USE_BH else struct.pack(FMT, *record)

def decode_bh(payload):
    """bytes -> (timestamp_ms, pwm_pct, rpm); raises on bad data"""
    return _dec.decode(payload) if USE_BH else struct.unpack(FMT, payload)
