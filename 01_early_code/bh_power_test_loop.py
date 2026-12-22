"""
BH Power/Timing Test Loop -- Varied Message Pool
==================================================

Fixes a real bias flagged during testing: looping the SAME message millions
of times lets the CPU's branch predictor and cache learn the pattern,
making decode look artificially fast/cheap compared to real, varied
traffic. This script cycles through a pool of different messages instead --
mixed lengths, mixed warm/cold words -- so timing and (if wrapped in a
power meter) power numbers reflect realistic heterogeneous input.

USAGE (for CPU/power testing with Intel Power Gadget on Windows):
  1. Start Intel Power Gadget logging.
  2. Run: python bh_power_test_loop.py 5000000
     (5 million iterations is a reasonable starting point -- adjust so the
      run lasts at least 30-60 seconds, long enough for a stable power log.)
  3. Stop logging once the script finishes and prints its summary.
  4. Subtract your idle-power baseline from the logged average, multiply by
     duration, divide by iteration count -> energy per decode.

This script only exercises the CPU-side decode -- it does not open a
network connection, so it isolates compute cost from transmission cost.
"""

import sys
import time
import random

from gravity_rule_v2 import pack_stack_node, unpack_node

TOY_LEXICON = {
    "system": 5, "alert": 12, "status": 9, "critical": 3,
    "temperature": 7, "sensor": 21, "value": 2, "ok": 4,
    "warning": 8, "error": 11,
}

# A deliberately varied pool: different lengths, different mixes of
# known ("warm") and unknown ("cold") words, so no single pattern dominates.
MESSAGE_POOL = [
    "system alert critical",
    "sensor temperature value ok",
    "warning error status",
    "system critical humidity fluctuation pressure",
    "ok",
    "sensor alert warning critical error status value temperature",
    "unknown_field_7 system alert",
    "temperature value",
    "critical error error warning",
    "system status ok sensor value",
]


def encode_message(text: str):
    """One primitive per node (matches the sender/receiver's safe mode)."""
    packets = []
    for word in text.lower().split():
        pid = TOY_LEXICON.get(word, 1)  # unknown words fall back to id 1
        packets.append(pack_stack_node([pid]))
    return packets


def decode_message(packets):
    words = []
    for raw in packets:
        node = unpack_node(raw)
        words.append(node.primitive_ids)
    return words


def run_loop(iterations: int):
    # Pre-encode the whole pool once so the loop below measures DECODE cost
    # specifically, not encode cost mixed in.
    encoded_pool = [encode_message(msg) for msg in MESSAGE_POOL]

    print(f"Running {iterations:,} decode iterations over a pool of "
          f"{len(MESSAGE_POOL)} varied messages...")
    print("(cycling through the pool, not repeating one message)")

    t_start = time.perf_counter()
    total_nodes_decoded = 0
    for i in range(iterations):
        packets = encoded_pool[i % len(encoded_pool)]
        decode_message(packets)
        total_nodes_decoded += len(packets)
    t_end = time.perf_counter()

    elapsed = t_end - t_start
    print(f"\nDone.")
    print(f"Total wall time: {elapsed:.3f} seconds")
    print(f"Total nodes decoded: {total_nodes_decoded:,}")
    print(f"Average time per decode call: {elapsed / iterations * 1e6:.4f} microseconds")
    print(f"Average time per node: {elapsed / total_nodes_decoded * 1e9:.2f} nanoseconds")
    print("\nIf you logged power during this run:")
    print("  energy_per_decode = (avg_power_watts - idle_power_watts) * "
          f"{elapsed:.3f}s / {iterations:,}")


if __name__ == "__main__":
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    random.seed(42)  # reproducible run
    run_loop(iterations)
