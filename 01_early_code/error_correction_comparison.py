"""
BH Error-Correction Overhead Comparison -- 4 Variants
========================================================
Compares byte-overhead cost across four combinations of the error-
correction ideas discussed for BH. This is a first-pass STRUCTURAL/
ANALYTICAL model based on standard coding-theory formulas -- NOT a
full bit-level Hamming or Reed-Solomon codec implementation (that's
real future engineering work, out of scope for a single-session
comparison). The Decoder Semantic Check IS fully implemented and real,
since it costs zero extra bits and reuses the existing classifier.

VARIANTS:
  V1: Hamming + Decoder Semantic Check
  V2: Hamming + Decoder Semantic Check + Prime Checksum + Reed-Solomon
  V3: Hamming + Decoder Semantic Check + Prime Checksum
  V4: Hamming + Prime Checksum

OVERHEAD MODELS USED (standard formulas, cited):
  - Hamming: protecting a 16-bit node needs 5 parity bits (smallest r
    such that 2^r >= 16+r+1). Rounded up to a full byte for byte-aligned
    transmission -> +1 byte per node (a real, honest 50% overhead on a
    2-byte node -- not hidden).
  - Decoder Semantic Check: 0 extra bytes. Reuses the existing
    contradiction/near-synonym classifier at decode time.
  - Prime Checksum: +1 byte per node (small modular checksum, catches
    single-symbol corruption, does not correct).
  - Reed-Solomon: modeled as 2 parity bytes shared across each 4-node
    block (corrects 1 symbol error per block) -> +0.5 bytes/node
    amortized. This is a standard RS(n,k) overhead ratio, not a full
    Galois-field encoder -- flagged honestly as a modeled estimate.
"""

from gravity_rule_v2 import pack_stack_node
from generate_all_combos import classify, PRIMITIVES, IDX

BYTES_PER_NODE = 2

OVERHEAD_PER_NODE = {
    "hamming": 1.0,
    "decoder_check": 0.0,
    "prime": 1.0,
    "reed_solomon": 0.5,
}

VARIANTS = {
    "V1: Hamming + Decoder Check": ["hamming", "decoder_check"],
    "V2: All Four (Hamming+Check+Prime+RS)": ["hamming", "decoder_check", "prime", "reed_solomon"],
    "V3: Hamming + Decoder Check + Prime": ["hamming", "decoder_check", "prime"],
    "V4: Hamming + Prime": ["hamming", "prime"],
}


def decoder_semantic_check(primitive_names):
    """
    REAL, implemented check -- not modeled. Reuses the actual
    contradiction/near-synonym classifier built for vocabulary curation.
    Returns True if the combination is flagged as implausible (likely
    corrupted), False if it looks like a legitimate combination.
    """
    idx = tuple(IDX[n] for n in primitive_names if n in IDX)
    if len(idx) < 2:
        return False  # can't evaluate single primitives for contradiction
    tier, reason = classify(idx)
    return tier in ("RESERVE", "WEAK")  # flagged as implausible


def overhead_for_variant(variant_techniques, node_count):
    total_extra_bytes = sum(OVERHEAD_PER_NODE[t] for t in variant_techniques) * node_count
    return total_extra_bytes


if __name__ == "__main__":
    # Use the same 7-primitive test case from earlier sessions for continuity
    test_primitives = [5, 12, 9, 3, 7, 21, 2]
    node_count = 3  # per the v2 packing scheme: [5,12,9] [3,7,21] [2] + 2 bubble links
    bubble_links = 2
    total_nodes = node_count + bubble_links

    base_bytes = total_nodes * BYTES_PER_NODE
    print(f"Base encoding (no error correction): {total_nodes} nodes = {base_bytes} bytes\n")

    print(f"{'Variant':<42}{'Extra bytes':>14}{'Total bytes':>14}{'Overhead %':>13}")
    print("-" * 83)
    for name, techniques in VARIANTS.items():
        extra = overhead_for_variant(techniques, total_nodes)
        total = base_bytes + extra
        pct = 100 * extra / base_bytes
        print(f"{name:<42}{extra:>14.1f}{total:>14.1f}{pct:>12.1f}%")

    print("\n" + "=" * 60)
    print("Decoder Semantic Check -- REAL test (not modeled)")
    print("=" * 60)
    test_cases = [
        (["Circle", "Infinity", "Dot"], "Black Hole (legitimate)"),
        (["Tri-Up", "Tri-Inv"], "change + no-change (should flag)"),
        (["H-Line", "V-Line"], "peer-link + hierarchy-link (should flag)"),
        (["Square", "Dot", "Spiral"], "Database (legitimate)"),
    ]
    for names, label in test_cases:
        flagged = decoder_semantic_check(names)
        status = "FLAGGED as implausible" if flagged else "passes as legitimate"
        print(f"  {label:<40} -> {status}")

    print("\nNOTE: Hamming and Reed-Solomon overhead figures above are")
    print("structural estimates from standard coding-theory formulas, not")
    print("full bit-level codec implementations. The Decoder Semantic")
    print("Check is real and tested. Recommend V3 or V1 as the honest")
    print("starting point for the paper -- V2 (all four) shows the")
    print("ceiling cost, useful for comparison but likely more overhead")
    print("than needed given the Decoder Check already catches a real")
    print("class of errors for free.")
