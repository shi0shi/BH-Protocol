"""Replay one fan run through "smart silence", BH vs CBOR with the SAME rule.
python silence_test.py ground_truth.csv [--loss 0.05]
Rule: quiet while PWM is unchanged and RPM is within X of the last value sent; "still here" every 2 s.
The phone CONFIRMS a quiet stretch only when the next packet arrives with the next counter number."""
import argparse, binascii, csv, random, struct
from bh_codec import _ue, _nodes, _zz, _unzz

X, HEARTBEAT = 100, 20            # RPM, samples (20 = 2 s at 10 Hz)

def bh_body(v):
    s = []
    for n in v: _ue(s, _zz(n))
    return _nodes(s)

def bh_read(b):
    slots = [x for (w,) in struct.iter_unpack(">H", b) for x in (w >> 10 & 31, w >> 5 & 31, w & 31)]
    it, out = iter(slots), []
    for _ in range(3):
        v = next(it)
        if v == 31:
            v, sh = 0, 0
            while True:
                c = next(it); v |= (c & 15) << sh; sh += 4
                if not c & 16: break
            v += 31
        out.append(_unzz(v))
    return out

def cbor_body(v):                 # array of 3 unsigned integers (RFC 8949)
    out = b"\x83"
    for n in v:
        out += bytes([n]) if n < 24 else bytes([24, n]) if n < 256 else b"\x19" + struct.pack(">H", n)
    return out

def cbor_read(b):
    i, out = 1, []
    for _ in range(3):
        h = b[i]; i += 1
        if h == 24: h = b[i]; i += 1
        elif h == 25: h = struct.unpack(">H", b[i:i+2])[0]; i += 2
        out.append(h)
    return out

def run(rows, body, read, loss, silent):
    rng = random.Random(404)
    seq, sent, prev = 0, None, None
    packets = size = wrong = 0
    confirmed = set()
    for i, (pwm, rpm) in enumerate(rows):
        if not (not silent or sent is None or pwm != sent[1] or abs(rpm - sent[2]) > X
                or i - sent[0] >= HEARTBEAT or i == len(rows) - 1):
            continue
        sent = (i, pwm, rpm)
        head = bytes([seq]) + body(sent)
        pkt = head + struct.pack(">H", binascii.crc_hqx(head, 0xFFFF))
        seq = (seq + 1) & 255
        packets += 1; size += len(pkt)
        if rng.random() < loss: continue
        got_seq, got = pkt[0], read(pkt[1:-2])
        confirmed.add(got[0]); wrong += rows[got[0]] != (got[1], got[2])
        if silent and prev and got_seq == (prev[0] + 1) & 255 and got[0] - prev[1] <= HEARTBEAT:
            for t in range(prev[1] + 1, got[0]):
                confirmed.add(t)
                wrong += rows[t][0] != prev[2] or abs(rows[t][1] - prev[3]) > X
        prev = (got_seq, got[0], got[1], got[2])
    return packets, size, wrong, 1 - len(confirmed) / len(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("truth"); ap.add_argument("--loss", type=float, default=0.0)
    a = ap.parse_args()
    rows = [(int(r["target_pwm_pct"]), int(r["actual_rpm"])) for r in csv.DictReader(open(a.truth))]
    print(f"{len(rows)} samples, X = {X} RPM, loss {a.loss:.0%}")
    for name, body, read in (("BH", bh_body, bh_read), ("CBOR", cbor_body, cbor_read)):
        for silent in (False, True):
            p, s, w, u = run(rows, body, read, a.loss, silent)
            print(f"{name:5}{'silent' if silent else 'every sample':13} packets {p:5}  bytes {s:6}  wrong {w}  unconfirmed {u:.1%}")
