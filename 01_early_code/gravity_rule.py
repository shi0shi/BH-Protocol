"""
Black Hole (BH) -- Gravity Rule Node Compiler (Reference Implementation)
=========================================================================

Implements Algorithm 1 (The Gravity Rule) from the BH whitepaper, using a
1-bit Stack/Bubble flag to resolve the decoding ambiguity flagged in review:
the original design had no way for a decoder to tell whether a node was
stacking onto the current origin or bubbling to a new one.

PACKET LAYOUT (16 bits total, zero bits wasted either way):

  Bit 15 (MSB)        : Stack/Bubble flag
                          0 = STACK  (add this primitive to the current origin)
                          1 = BUBBLE (open a new origin at X,Y and plot there)

  If flag == 0 (STACK):
      Bits 0-14         : Primitive ID (15 bits -> 32,768 possible IDs)
      (X/Y are implicit -- same as whatever the current active origin is,
       so no coordinate bits are needed or wasted here)

  If flag == 1 (BUBBLE):
      Bits 10-14        : Primitive ID   (5 bits -> 32 possible IDs)
      Bits 5-9          : X offset       (5 bits -> 0-31)
      Bits 0-4          : Y offset       (5 bits -> 0-31)

This matches the whitepaper's "32x32 local grid per origin" constraint from
Section V, and reuses all 15 non-flag bits in both cases rather than
reserving fixed-width fields that go unused half the time.

KNOWN OPEN GAPS (left as TODOs on purpose, not silently assumed away):
  1. Where do Reserved Geometric Keyword IDs (Data Envelope, Origin Reset,
     Data Query, etc.) live -- in the 15-bit STACK space, the 5-bit BUBBLE
     space, or a reserved sub-range of both? Not yet specified anywhere in
     the whitepaper. Placeholder below picks ID 0 in STACK space; this is
     NOT a real design decision, just a stand-in.
  2. Bubble-target coordinate selection (_next_bubble_coord) is a naive
     walk, not a defined allocation policy. The real spec needs rules for
     this (e.g. does the compiler pick the nearest free cell? A fixed
     direction? Does it matter for parity/error-correction later?).
  3. This script only implements STACK/BUBBLE node packing -- it does not
     implement Dyad/Emergent-Lexicon disambiguation, Origin Reset handling,
     Data Envelope binary passthrough, or JIT emergent-glyph definitions.
     Those are separate, currently-unspecified subsystems.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional

MAX_HEAVY_PRIMITIVES_PER_ORIGIN = 3  # the whitepaper's stacking limit


@dataclass
class Node:
    flag: int                       # 0 = stack, 1 = bubble
    primitive_id: int
    origin: Optional[Tuple[int, int]]
    raw_bits: int                   # the packed 16-bit integer


# --------------------------------------------------------------------------
# Packing / unpacking
# --------------------------------------------------------------------------

def pack_stack_node(primitive_id: int) -> int:
    if not (0 <= primitive_id <= 0x7FFF):
        raise ValueError("primitive_id out of range for 15-bit STACK field (0-32767)")
    return (0 << 15) | primitive_id


def pack_bubble_node(primitive_id: int, x: int, y: int) -> int:
    if not (0 <= primitive_id <= 31):
        raise ValueError("primitive_id out of range for 5-bit BUBBLE field (0-31)")
    if not (0 <= x <= 31) or not (0 <= y <= 31):
        raise ValueError("x/y offset out of range for 5-bit field (0-31)")
    return (1 << 15) | (primitive_id << 10) | (x << 5) | y


def unpack_node(raw: int) -> Node:
    flag = (raw >> 15) & 0x1
    if flag == 0:
        primitive_id = raw & 0x7FFF
        return Node(flag=flag, primitive_id=primitive_id, origin=None, raw_bits=raw)
    else:
        primitive_id = (raw >> 10) & 0x1F
        x = (raw >> 5) & 0x1F
        y = raw & 0x1F
        return Node(flag=flag, primitive_id=primitive_id, origin=(x, y), raw_bits=raw)


# --------------------------------------------------------------------------
# The Gravity Rule compiler
# --------------------------------------------------------------------------

class GravityRuleCompiler:
    """
    Given a sequence of semantic primitive IDs, decides for each one whether
    to STACK it at the current origin or BUBBLE to a new origin, per the
    3-Heavy-Primitive stacking limit -- and actually emits packed 16-bit
    packets, instead of asserting a byte count.
    """

    def __init__(self):
        self.active_origin: Tuple[int, int] = (0, 0)
        self.local_count: int = 0
        self._next_free_coord = 1  # naive placeholder allocator -- see TODO #2 above
        self.packets: List[int] = []
        self.trace: List[str] = []

    def compile(self, primitive_ids: List[int]) -> List[int]:
        for pid in primitive_ids:
            self._process_primitive(pid)
        return self.packets

    def _process_primitive(self, primitive_id: int):
        if self.local_count < MAX_HEAVY_PRIMITIVES_PER_ORIGIN:
            # Step 4 of the Gravity Rule: Stack
            packet = pack_stack_node(primitive_id)
            self.packets.append(packet)
            self.local_count += 1
            self.trace.append(
                f"STACK  id={primitive_id:>3} at origin {self.active_origin} "
                f"(count={self.local_count}/{MAX_HEAVY_PRIMITIVES_PER_ORIGIN}) "
                f"-> 0x{packet:04X}"
            )
        else:
            # Step 5 of the Gravity Rule: Bubble
            new_x, new_y = self._next_bubble_coord()
            # BUBBLE space only has 5 bits (0-31) for the primitive id --
            # real IDs will need a proper mapping table, not modulo wraparound.
            bubble_id = primitive_id % 32
            packet = pack_bubble_node(bubble_id, new_x, new_y)
            self.packets.append(packet)
            self.active_origin = (new_x, new_y)
            self.local_count = 1  # the bubbled primitive now occupies the new origin
            self.trace.append(
                f"BUBBLE id={primitive_id:>3} (encoded as {bubble_id}) "
                f"-> new origin {self.active_origin} -> 0x{packet:04X}"
            )

    def _next_bubble_coord(self) -> Tuple[int, int]:
        # PLACEHOLDER allocation strategy -- just walks the 32x32 grid in
        # order. The real spec needs an actual rule here (see TODO #2).
        coord = self._next_free_coord
        self._next_free_coord += 1
        return (coord % 32, coord // 32)

    def print_trace(self):
        for line in self.trace:
            print(line)


def origin_reset_packet() -> int:
    """
    Packs the reserved Origin Reset keyword.
    PLACEHOLDER: whitepaper does not yet define which ID range is reserved
    for keywords vs. ordinary primitives. ID 0 is a stand-in, not a decision.
    """
    RESERVED_ORIGIN_RESET_ID = 0
    return pack_stack_node(RESERVED_ORIGIN_RESET_ID)


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------

if __name__ == "__main__":
    # 7 semantic primitives: first 3 stack at origin (0,0), the rest bubble
    # in groups of up to 3 since they exceed the stacking limit.
    example_primitives = [5, 12, 9, 3, 7, 21, 2]

    compiler = GravityRuleCompiler()
    packets = compiler.compile(example_primitives)

    print("=== Gravity Rule Compilation Trace ===")
    compiler.print_trace()

    print("\n=== Resulting Packet Stream (decoded back) ===")
    for i, p in enumerate(packets):
        node = unpack_node(p)
        kind = "STACK " if node.flag == 0 else "BUBBLE"
        print(f"Node {i}: 0x{p:04X}  {kind}  primitive_id={node.primitive_id}  origin={node.origin}")

    print(f"\nTotal packets: {len(packets)}")
    print(f"Total bytes:   {len(packets) * 2}")
    print("\nNOTE: this byte count is real (computed from actual packed packets),")
    print("not asserted -- but it still excludes Reserved Keyword handling,")
    print("JIT glyph definition overhead, and Origin Reset framing, which are")
    print("separate unspecified subsystems (see module docstring).")
