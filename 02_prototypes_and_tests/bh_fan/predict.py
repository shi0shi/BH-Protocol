"""Prediction library for the fan (integer math, so both ends get the same guess).
python predict.py calibration.csv test.csv [--loss 0.05]
Learn from one run, test on a DIFFERENT run. Guesses: 0 hold, 1 trend, 2 link (PWM -> RPM with lag)."""
import argparse, binascii, csv, json, random, struct
from bh_codec import _ue, _nodes, _zz, _unzz

X_RPM, X_PWM, HEARTBEAT = 100, 2, 20

def load(path):
    return [(int(r["target_pwm_pct"]), int(r["actual_rpm"])) for r in csv.DictReader(open(path))]

def guess(pkt, lib, dt):
    """pkt = (tick, pwm, rpm, kind, pwm_step_x10, rpm_step) -> (pwm, rpm) dt samples later"""
    _, pwm, rpm, kind, pstep, rstep = pkt
    m = min(dt, 10)
    if kind == 0: return pwm, rpm
    if kind == 1: return max(0, min(100, pwm + pstep * m // 10)), max(0, rpm + rstep * m)
    now = pwm
    for t in range(1, dt + 1):
        now = max(0, min(100, pwm + pstep * min(t, 10) // 10))
        rpm += (max(0, (lib["a"] * now + lib["b"]) >> 8) - rpm) >> lib["k"]
    return now, rpm

def ok(g, row): return abs(g[0] - row[0]) <= X_PWM and abs(g[1] - row[1]) <= X_RPM

def learn(rows):
    pts = [(p, r) for i, (p, r) in enumerate(rows) if i >= 15 and all(q == p for q, _ in rows[i-15:i])]
    if len({p for p, _ in pts}) < 2: pts = rows
    n = len(pts); mx = sum(p for p, _ in pts) / n; my = sum(r for _, r in pts) / n
    a = sum((p - mx) * (r - my) for p, r in pts) / max(1, sum((p - mx) ** 2 for p, _ in pts))
    lib = {"a": round(a * 256), "b": round((my - a * mx) * 256)}
    def err(k):
        total = 0
        for i in range(0, len(rows) - 20, 5):
            r = rows[i][1]
            for p, real in rows[i+1:i+21]:
                r += (max(0, (lib["a"] * p + lib["b"]) >> 8) - r) >> k
                total += abs(r - real)
        return total
    lib["k"] = min(range(1, 6), key=err)
    return lib

def make_packet(rows, i, lib, kinds):
    j = max(0, i - 5); d = max(1, i - j)
    pstep = round((rows[i][0] - rows[j][0]) * 10 / d)
    rstep = round((rows[i][1] - rows[j][1]) / d)
    def make(k, t):
        return (t, *rows[t], k, pstep if k else 0, rstep if k == 1 else 0)
    def score(k):                      # which guess held longest on the recent past?
        s = max(0, i - 10); pkt = make(k, s); n = 0
        for t in range(s + 1, i + 1):
            if not ok(guess(pkt, lib, t - s), rows[t]): break
            n += 1
        return n
    return make(max(kinds, key=score), i)

def bh_body(v):
    s = []
    for n in v: _ue(s, _zz(n))
    return _nodes(s)

def cbor_body(v):
    out = bytes([0x80 + len(v)])
    for n in v:
        major, u = (0, n) if n >= 0 else (0x20, -1 - n)
        out += bytes([major | u]) if u < 24 else bytes([major | 24, u]) if u < 256 else bytes([major | 25]) + struct.pack(">H", u)
    return out

def run(rows, lib, kinds, body, loss):
    rng = random.Random(404)
    sent = prev = None
    seq = packets = size = wrong = 0
    used, confirmed = [0, 0, 0], set()
    for i, row in enumerate(rows):
        if not (sent is None or i - sent[0] >= HEARTBEAT or i == len(rows) - 1 or not ok(guess(sent, lib, i - sent[0]), row)):
            continue
        sent = make_packet(rows, i, lib, kinds)
        fields = sent[:3] if kinds == [0] else sent      # hold-only needs just 3 numbers
        packets += 1; used[sent[3]] += 1
        size += len(body(fields)) + 3                    # + counter and CRC-16
        seq += 1
        if rng.random() < loss: continue                 # lost packets; bit damage is caught by the CRC
        confirmed.add(i)
        if prev and seq == prev[0] + 1:
            for t in range(prev[1][0] + 1, i):
                confirmed.add(t)
                wrong += not ok(guess(prev[1], lib, t - prev[1][0]), rows[t])
        prev = (seq, sent)
    return packets, size, wrong, 1 - len(confirmed) / len(rows), used

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cal"); ap.add_argument("test"); ap.add_argument("--loss", type=float, default=0.0)
    a = ap.parse_args()
    lib, rows = learn(load(a.cal)), load(a.test)
    json.dump(lib, open("library.json", "w"))
    print(f"library {lib} ({len(json.dumps(lib))} B sent once, not counted below)")
    for fmt, body in (("BH", bh_body), ("CBOR", cbor_body)):
        for name, kinds in (("hold only", [0]), ("library", [0, 1, 2])):
            p, s, w, u, used = run(rows, lib, kinds, body, a.loss)
            print(f"{fmt:5}{name:10} packets {p:4} bytes {s:5} wrong {w} unconfirmed {u:.1%}"
                  + (f"  used hold/trend/link {used}" if len(kinds) > 1 else ""))
