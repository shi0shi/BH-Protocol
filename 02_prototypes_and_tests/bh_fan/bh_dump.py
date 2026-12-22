"""Turn a BH packet (hex) into readable text.  python bh_dump.py HEX [HEX ...]
Knows: BHO telemetry frames (start B7/B8) and BHE command bodies (leanc). Not yet: BH-R, BHK."""
import binascii, struct, sys
import bhe_ref
from bh_codec import _unzz

def numbers(slots):
    out, i = [], 0
    while i < len(slots):
        v = slots[i]; i += 1
        if v == 31:
            v, sh = 0, 0
            while i < len(slots):
                c = slots[i]; i += 1; v |= (c & 15) << sh; sh += 4
                if not c & 16: break
            v += 31
        out.append(v)
    return out

def dump(data):
    if not data: return "REFUSED: empty"
    if data[0] not in (0xB7, 0xB8):
        try:
            return f"BHE command (leanc, no CRC in this body): {bhe_ref.decode(data)}"
        except bhe_ref.BHEReject as e:
            return f"REFUSED as BHE: {e}"
    if len(data) < 5: return "REFUSED: too short"
    pkt = data[1:-2]
    n = pkt[1] & 127
    if len(pkt) != 2 + 2 * n: return f"REFUSED: header says {n} nodes, length disagrees"
    if binascii.crc_hqx(pkt, 0xFFFF) != struct.unpack(">H", data[-2:])[0]: return "REFUSED: CRC mismatch (damaged)"
    lines = [f"BHO frame: {'keyframe' if pkt[0] & 128 else 'update'}, counter {pkt[0] & 127}, "
             f"{'dense' if pkt[1] & 128 else 'sparse'}, {n} nodes, CRC ok"]
    slots = []
    for i, (w,) in enumerate(struct.iter_unpack(">H", pkt[2:])):
        s = [w >> 10 & 31, w >> 5 & 31, w & 31]; slots += s
        lines.append(f"  node {i}: {w:04X} -> slots {s}")
    nums = numbers(slots)
    if pkt[0] & 128: lines.append(f"  values: {[_unzz(v) for v in nums]}")
    else: lines.append(f"  raw numbers (changes/skips, need the earlier packets): {nums}")
    return "\n".join(lines)

if __name__ == "__main__":
    for h in sys.argv[1:]:
        try: print(dump(bytes.fromhex(h)))
        except ValueError: print(f"not hex: {h}")
