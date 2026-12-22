"""
BH Live Translation Benchmark v2
==================================

Integrates the v2 packed-node format (gravity_rule_v2.py) into the live
text benchmark. This surfaces a real design question that v1-vs-v2 testing
didn't: does multi-primitive packing apply WITHIN a single word's
composition (legitimate, unambiguous), or ACROSS separate words in a
sentence (real savings, but reopens the exact ambiguity problem flagged
against Blissymbolics)?

This script tests both, honestly, rather than picking the flattering number.
"""

import time
from typing import List, Tuple, Dict

from gravity_rule_v2 import pack_stack_node, pack_bubble_node, unpack_node

# --------------------------------------------------------------------------
# Toy vocabulary -- same as v1, word -> single primitive ID (1-31 range)
# --------------------------------------------------------------------------

TOY_LEXICON: Dict[str, int] = {
    "system": 5, "alert": 12, "status": 9, "critical": 3,
    "temperature": 7, "sensor": 21, "value": 2, "ok": 4,
    "warning": 8, "error": 11,
}

BYTES_PER_NODE = 2


class BHEncoderV2:
    """
    Two modes, kept separate on purpose:

    - encode_conservative(): each known word gets its OWN node (1 of 3
      slots used, 2 empty). This is the ambiguity-safe interpretation --
      a STACK node's 3 slots represent ONE word's internal composition,
      never multiple unrelated words. No cross-word compression here.

    - encode_aggressive(): packs up to 3 SEQUENTIAL words into one node,
      regardless of whether they're semantically related. Real byte
      savings -- but the decoder now has no way to tell "3 primitives
      forming one composite word" from "3 separate words that happened
      to fit in one packet". This is flagged explicitly as unresolved.

    JIT (cold-word) definitions use v2 packing legitimately in BOTH modes,
    because a word's own definition sequence genuinely IS one composite
    concept -- that's a valid use of multi-primitive packing either way.
    """

    def __init__(self):
        self.session_cache = set(TOY_LEXICON.keys())

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().replace(",", "").replace(".", "").split()

    def encode_conservative(self, text: str) -> Tuple[List[int], List[str]]:
        packets = []
        trace = []
        for word in self._tokenize(text):
            if word in self.session_cache:
                pid = TOY_LEXICON.get(word, 1)
                packets.append(pack_stack_node([pid]))
                trace.append(f"{word}: warm, own node (1/3 slots used)")
            else:
                # cold word: JIT definition packed as ONE composite node
                # (legitimate use -- the definition IS one concept)
                packets.append(pack_stack_node([1, 2, 3]))  # placeholder def-primitives
                self.session_cache.add(word)
                trace.append(f"{word}: COLD, JIT-defined as 1 packed node (was 3 in v1)")
        return packets, trace

    def encode_aggressive(self, text: str) -> Tuple[List[int], List[str]]:
        packets = []
        trace = []
        words = self._tokenize(text)
        # Greedy fill: up to 3 primitives per node, but a node may not hold the
        # same primitive twice (BHE no-duplicates rule) -- a repeat starts a
        # fresh node instead.
        chunk, ids_in_chunk = [], []

        def flush():
            if ids_in_chunk:
                packets.append(pack_stack_node(list(ids_in_chunk)))
                trace.append(f"{list(chunk)}: packed into ONE node (word boundary lost)")
                chunk.clear()
                ids_in_chunk.clear()

        for word in words:
            if word in self.session_cache:
                pid = TOY_LEXICON.get(word, 1)
            else:
                self.session_cache.add(word)
                pid = 31  # placeholder "cold marker" id
            if len(ids_in_chunk) == 3 or pid in ids_in_chunk:
                flush()
            chunk.append(word)
            ids_in_chunk.append(pid)
        flush()
        return packets, trace


def bytes_used(packets: List[int]) -> int:
    return len(packets) * BYTES_PER_NODE


if __name__ == "__main__":
    test_sentence = "system alert critical humidity fluctuation"

    print("=" * 70)
    print(f'Text: "{test_sentence}"')
    print("=" * 70)

    enc = BHEncoderV2()
    cons_packets, cons_trace = enc.encode_conservative(test_sentence)
    cons_bytes = bytes_used(cons_packets)

    enc2 = BHEncoderV2()
    aggr_packets, aggr_trace = enc2.encode_aggressive(test_sentence)
    aggr_bytes = bytes_used(aggr_packets)

    v1_bytes = len(test_sentence.split()) * BYTES_PER_NODE  # v1: 1 node per word, no cold-start fix
    v1_with_jit = (3 + 3 + 1 + 1 + 1) * BYTES_PER_NODE  # v1 cold words cost 3 nodes each (from earlier script)

    print("\n--- Conservative (word-boundary-safe) ---")
    for line in cons_trace:
        print(f"  {line}")
    print(f"  Total: {len(cons_packets)} nodes = {cons_bytes} bytes")

    print("\n--- Aggressive (cross-word packing, boundary info LOST) ---")
    for line in aggr_trace:
        print(f"  {line}")
    print(f"  Total: {len(aggr_packets)} nodes = {aggr_bytes} bytes")

    print(f"\n--- Comparison ---")
    print(f"  v1 (1 node/word, 3-node cold JIT): {v1_with_jit} bytes")
    print(f"  v2 conservative (safe, JIT-packed only): {cons_bytes} bytes")
    print(f"  v2 aggressive (unsafe, cross-word packed): {aggr_bytes} bytes")
    print("\n  Conservative mode is a real, unambiguous improvement over v1.")
    print("  Aggressive mode looks better on paper but currently has no rule")
    print("  telling the decoder where one word ends and the next begins --")
    print("  that's a genuine open problem, not a solved optimization.")
