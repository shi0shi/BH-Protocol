#!/usr/bin/env python3
"""
arinc_vs_bho.py - ARINC 661 vs BHO on the same moon-base panel and the same 60 s of telemetry.

ARINC 661 runtime messages (layout from the standard, as documented by the J661 project):
  buffer header 8 bytes (A661_BEGIN_BLOCK, layer, context, block size) + end 4 bytes (A661_END_BLOCK + pad)
  per widget: A661_CMD_SET_PARAMETER header 8 bytes (command, size, widget id, pad)
  per parameter: 16-bit parameter id + value, padded to 32 bits: 4 bytes for a small value
  (colour/style), 8 bytes for a 32-bit number
Generous to ARINC: it sends only widgets whose shown value changed, numbers as one 32-bit value
(not text), the chart as one new point per update, and a full refresh every 20 updates (2 s), like BHO.
Not counted for ARINC: the network underneath (AFDX/UDP/IP headers), which BHO doesn't need.

Bad link: the same bad luck as the BHO test (5% lost, 3% corrupted). A corrupted ARINC packet is
assumed to be dropped by the network's own CRC. ARINC 661 has no sequence numbers or freshness rule,
so after a loss the screen keeps showing the old value as if it were current.
"""
import numpy as np

from make_stream import CHANNELS, telemetry

N_NUM = 6                 # number channels shown with value + bar (channel 6 is the clock)
BAR_W = 228

def shown(ch, v):
    """What the screen shows for a value (formatted number) - changes only when this changes."""
    dec = CHANNELS[ch][1]
    return round(v / 10 ** dec, dec) if dec else v

def bar_px(ch, v):
    _, _, _, lo, hi, bmin, bmax = CHANNELS[ch]
    return int(np.clip((v - bmin) * BAR_W // (bmax - bmin), 0, BAR_W))

def alarm(ch, v):
    _, _, _, lo, hi, *_ = CHANNELS[ch]
    return v < lo or v > hi

def arinc_updates(vals):
    """Bytes per update for ARINC 661, and which number widgets each update carries."""
    sizes, carried = [], []
    prev = None
    for t, row in enumerate(vals):
        full = prev is None or t % 20 == 0
        body = 0
        nums = set()
        for ch in range(N_NUM):
            v = row[ch]
            num_changed = full or shown(ch, v) != shown(ch, prev[ch])
            col_changed = full or alarm(ch, v) != alarm(ch, prev[ch])
            if num_changed or col_changed:                      # number widget
                body += 8 + (8 if num_changed else 0) + (4 if col_changed else 0)
                nums.add(ch)
            if full or bar_px(ch, v) != bar_px(ch, prev[ch]) or col_changed:   # bar widget
                body += 8 + 8 + (4 if col_changed else 0)
        body += 8 + 8                                           # chart: one new point
        if full or row[6] != prev[6]:
            body += 8 + 8                                       # clock
            nums.add(6)
        any_alarm = any(alarm(c, row[c]) for c in range(N_NUM))
        if full or any_alarm != any(alarm(c, prev[c]) for c in range(N_NUM)):
            body += 8 + 4                                       # status bar colour
        sizes.append(8 + body + 4)
        carried.append((full, nums))
        prev = row
    return sizes, carried

def lossy_check(vals, carried, fate):
    """Screen state after each received ARINC packet, compared with the real values."""
    screen = [None] * 7
    wrong = checks = 0
    for t, row in enumerate(vals):
        if fate[t] < 0.08:                    # lost or corrupted (dropped by the network)
            continue
        full, nums = carried[t]
        for ch in nums:
            screen[ch] = shown(ch, row[ch]) if ch < 6 else row[ch]
        for ch in range(7):
            if screen[ch] is None:
                continue
            checks += 1
            real = shown(ch, row[ch]) if ch < 6 else row[ch]
            wrong += screen[ch] != real
    return wrong, checks

def main():
    vals = telemetry()
    sizes, carried = arinc_updates(vals)
    fate = np.random.default_rng(9).random(len(vals))      # same bad luck as make_stream.py
    wrong, checks = lossy_check(vals, carried, fate)
    keys = [s for s, (f, _) in zip(sizes, carried) if f]
    rest = [s for s, (f, _) in zip(sizes, carried) if not f]
    print("Same panel, same 60 s of telemetry, 10 updates per second.\n")
    print(f"{'':<34}{'ARINC 661':>12}{'BHO':>8}{'BHO sealed':>12}")
    print(f"{'bytes per update (average)':<34}{np.mean(sizes):>12.1f}{10.5:>8.1f}{12.5:>12.1f}")
    print(f"{'  full refresh (every 2 s)':<34}{np.mean(keys):>12.1f}{24.0:>8.1f}{'':>12}")
    print(f"{'  normal update':<34}{np.mean(rest):>12.1f}{9.8:>8.1f}{'':>12}")
    print(f"{'kbit/s':<34}{sum(sizes) * 8 / 60 / 1000:>12.2f}{0.84:>8.2f}{1.0:>12.2f}")
    print(f"\nBad link (5% lost + 3% corrupted, dropped):")
    print(f"  ARINC 661: numbers checked {checks}, WRONG NUMBERS SHOWN {wrong} "
          f"({wrong / checks * 100:.1f}%) - old values shown as if current, nothing greyed out")
    print(f"  BHO:       numbers checked 2261, WRONG NUMBERS SHOWN 0 (frozen/greyed instead)")
    print(f"\nARINC 661 is {np.mean(sizes) / 10.5:.1f}x the bytes of BHO "
          f"({np.mean(sizes) / 12.5:.1f}x sealed BHO), before its network headers.")

if __name__ == "__main__":
    main()
