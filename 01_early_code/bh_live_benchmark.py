"""
BH Live Translation Benchmark
==============================

Measures REAL wall-clock encode/decode time for a toy BH vocabulary vs.
plain UTF-8, and computes a theoretical wire-time / transmit-energy
comparison. This is intentionally honest about what it does and doesn't
prove:

WHAT THIS ACTUALLY MEASURES (real):
  - Python-level encode/decode latency for a small fixed vocabulary.
  - Byte counts for BH vs UTF-8, INCLUDING first-use ("cold") JIT
    definition overhead, not just warm-cache best case.

WHAT THIS DOES NOT PROVE:
  - This is a Python reference implementation, not the "bare-metal C/Rust"
    version the roadmap describes. Python's per-call overhead (function
    calls, dict lookups) will dominate the actual bit-packing cost, which
    is trivial. A real C implementation would be far faster and the
    Python numbers here should NOT be reported as final performance
    numbers -- only as relative shape (does BH need more or fewer
    operations than UTF-8 for the same content).
  - The vocabulary below (TOY_LEXICON) is illustrative, not the final
    BH dictionary -- it's just enough words to run a real benchmark
    instead of hand-typing byte counts.
  - No GPU work happens here on purpose -- bit-packing a 16-bit int is not
    a parallelizable, GPU-shaped workload. Don't burn 3090 cycles on this.

HOW TO GET REAL POWER NUMBERS (if you want them):
  - CPU: on Windows, Intel Power Gadget logs i9-12900K package power (W)
    during a run. Wrap the `time_encode()` calls below in a loop of
    ~10,000,000 iterations so the run lasts long enough to log, then
    divide total energy by iteration count for energy-per-encode. Expect
    this number to be very small and close to measurement noise --
    that's a legitimate finding, not a failed test.
  - Network: this script does NOT need real hardware. It computes
    theoretical time-on-air and transmit energy from byte count, a
    chosen bandwidth, and a chosen transmit power -- see
    theoretical_wire_cost() at the bottom. Real numbers depend on your
    actual radio hardware and modulation scheme, which BH itself has no
    control over.
"""

import time
import json
from typing import List, Tuple, Dict

# --------------------------------------------------------------------------
# Toy vocabulary (illustrative only -- see module docstring)
# --------------------------------------------------------------------------

# Words the receiver is assumed to already know (warm / base lexicon).
TOY_LEXICON: Dict[str, int] = {
    "system": 5, "alert": 12, "status": 9, "critical": 3,
    "temperature": 7, "sensor": 21, "value": 2, "ok": 4,
    "warning": 8, "error": 11,
}

JIT_DEFINITION_NODE_COST = 3  # nodes needed to define a new word the first
                               # time (new-ID, colon, base-primitives) --
                               # per Section VI of the whitepaper. Illustrative.

BYTES_PER_NODE = 2  # fixed 16-bit packet size


class BHEncoder:
    """
    Simulates encoding a short text into BH nodes using the toy lexicon,
    with realistic cold-start JIT cost the first time a word is seen,
    and warm reuse afterward (simulating receiver-side LRU cache hits).
    """

    def __init__(self):
        self.session_cache = set(TOY_LEXICON.keys())  # starts warm w/ base lexicon
        self.node_count = 0

    def encode(self, text: str) -> Tuple[int, List[str]]:
        """Returns (node_count, trace) for encoding the given text."""
        self.node_count = 0
        trace = []
        words = text.lower().replace(",", "").replace(".", "").split()

        for word in words:
            if word in self.session_cache:
                self.node_count += 1  # one node: known symbol
                trace.append(f"{word}: warm (1 node)")
            else:
                self.node_count += 1 + JIT_DEFINITION_NODE_COST
                self.session_cache.add(word)  # now cached for reuse
                trace.append(f"{word}: COLD, JIT-defined ({1 + JIT_DEFINITION_NODE_COST} nodes)")

        return self.node_count, trace

    def bytes_used(self) -> int:
        return self.node_count * BYTES_PER_NODE


def time_encode(text: str, iterations: int = 100_000) -> float:
    """Real wall-clock time (seconds) for `iterations` encodes of `text`."""
    start = time.perf_counter()
    for _ in range(iterations):
        enc = BHEncoder()
        enc.encode(text)
    end = time.perf_counter()
    return end - start


def time_utf8(text: str, iterations: int = 100_000) -> float:
    start = time.perf_counter()
    for _ in range(iterations):
        _ = text.encode("utf-8")
    end = time.perf_counter()
    return end - start


def theoretical_wire_cost(num_bytes: int, bandwidth_bps: float, tx_power_watts: float):
    """
    Purely arithmetic -- no hardware needed. Computes time-on-air and
    energy to transmit `num_bytes` at a given bandwidth and transmit power.
    Plug in real radio specs for your actual application to get real numbers.
    """
    bits = num_bytes * 8
    time_on_air_sec = bits / bandwidth_bps
    energy_joules = tx_power_watts * time_on_air_sec
    return time_on_air_sec, energy_joules


if __name__ == "__main__":
    test_sentences = [
        "system alert critical temperature",          # all warm-cache words
        "system alert critical humidity fluctuation",  # 2 cold words
    ]

    print("=" * 70)
    print("PART 1: Byte count comparison (cold vs warm), real computation")
    print("=" * 70)
    for sentence in test_sentences:
        enc = BHEncoder()
        node_count, trace = enc.encode(sentence)
        bh_bytes = enc.bytes_used()
        utf8_bytes = len(sentence.encode("utf-8"))

        print(f"\nText: \"{sentence}\"")
        for line in trace:
            print(f"  {line}")
        print(f"  BH total:   {node_count} nodes = {bh_bytes} bytes")
        print(f"  UTF-8 total: {utf8_bytes} bytes")
        winner = "BH" if bh_bytes < utf8_bytes else "UTF-8"
        print(f"  --> {winner} is smaller for this message")

    print("\n" + "=" * 70)
    print("PART 2: Real wall-clock timing (Python-level, see caveats in docstring)")
    print("=" * 70)
    sentence = test_sentences[0]
    iters = 100_000
    bh_time = time_encode(sentence, iters)
    utf8_time = time_utf8(sentence, iters)
    print(f"\nOver {iters:,} iterations of \"{sentence}\":")
    print(f"  BH encode:   {bh_time*1e6/iters:.3f} microseconds/call")
    print(f"  UTF-8 encode: {utf8_time*1e6/iters:.3f} microseconds/call")
    print("  NOTE: UTF-8 encode is a single C-level call in Python; BH here is")
    print("  pure-Python dict lookups + loop overhead. This is NOT an apples-to-")
    print("  apples systems-level comparison -- a C/Rust BH encoder is needed")
    print("  before this timing number means anything for real performance claims.")

    print("\n" + "=" * 70)
    print("PART 3: Theoretical wire-time / energy (arithmetic, no hardware needed)")
    print("=" * 70)
    # Example: a narrowband IoT-style radio link
    bandwidth = 250_000       # bits/sec, e.g. a Zigbee-class radio
    tx_power = 0.1            # watts, e.g. a typical low-power radio TX

    bh_bytes = BHEncoder().encode(test_sentences[0])[0] * BYTES_PER_NODE
    utf8_bytes = len(test_sentences[0].encode("utf-8"))

    bh_air, bh_energy = theoretical_wire_cost(bh_bytes, bandwidth, tx_power)
    utf8_air, utf8_energy = theoretical_wire_cost(utf8_bytes, bandwidth, tx_power)

    print(f"\nAssuming {bandwidth:,} bps bandwidth, {tx_power} W transmit power:")
    print(f"  BH:    {bh_bytes} bytes -> {bh_air*1000:.3f} ms on-air, {bh_energy*1000:.4f} mJ")
    print(f"  UTF-8: {utf8_bytes} bytes -> {utf8_air*1000:.3f} ms on-air, {utf8_energy*1000:.4f} mJ")
    print("\n  Swap `bandwidth` and `tx_power` above for your real radio's specs")
    print("  to get numbers that mean something for your actual application.")
