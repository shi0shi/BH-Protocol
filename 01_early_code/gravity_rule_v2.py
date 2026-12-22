"""
Black Hole (BH) -- Gravity Rule Compiler v2: Real Multi-Primitive Packing
===========================================================================

Fixes the gap found by running v1: raising the stack limit changed which
nodes were STACK vs BUBBLE, but every node still carried exactly one
primitive, so total byte count never moved. v2 actually packs up to 3
primitives into a single 16-bit node, and makes BUBBLE a pure link (no
primitive payload), so compression now reflects real savings.

PACKET LAYOUT v2 (16 bits total):

  Bit 15 : flag (0 = STACK, 1 = BUBBLE)

  If flag == 0 (STACK): three 5-bit primitive slots, filled in order.
      Bits 10-14 : primitive #1 (0 = empty slot)
      Bits 5-9   : primitive #2 (0 = empty slot)
      Bits 0-4   : primitive #3 (0 = empty slot)
      -> Values 1-31 are real primitive IDs (31 usable primitives;
         ID 0 is reserved as "slot unused"). Order is preserved by slot
         position, matching the "order matters" decision already made
         for the vocabulary.

  If flag == 1 (BUBBLE): pure link to a new origin, carries no primitive.
      Bits 8-14 : X offset (7 bits, 0-127)
      Bits 0-7  : Y offset (8 bits, 0-255)

WHY THIS MATTERS BEYOND COMPRESSION:
  This also answers the earlier "flat ID table" critique. A flat lookup
  table needs an external dictionary mapping ~30,000 numbers to meanings.
  This packed-slot scheme reaches the same information capacity
  (31 + 31^2 + 31^3 ~= 30,783 addressable ordered stacks) WITHOUT needing
  any external table at all -- the meaning of a packet is computable
  directly from its three slot values and the base primitive definitions.
  It's self-describing rather than requiring a lookup.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional

MAX_PRIMITIVES_PER_STACK = 3
EMPTY_SLOT = 0  # reserved sentinel; real primitive IDs are 1-31


@dataclass
class Node:
    kind: str                        # "STACK" or "BUBBLE"
    primitive_ids: Optional[List[int]]
    origin: Optional[Tuple[int, int]]
    raw_bits: int


def pack_stack_node(primitive_ids: List[int]) -> int:
    if len(primitive_ids) > MAX_PRIMITIVES_PER_STACK:
        raise ValueError(f"stack of {len(primitive_ids)} exceeds max {MAX_PRIMITIVES_PER_STACK}")
    # Well-formedness constraint (established after v2 was first written, now enforced):
    # no duplicate primitive within one stack.
    non_empty = [pid for pid in primitive_ids if pid != EMPTY_SLOT]
    if len(non_empty) != len(set(non_empty)):
        raise ValueError(f"duplicate primitive in stack {primitive_ids} -- not well-formed")
    slots = list(primitive_ids) + [EMPTY_SLOT] * (MAX_PRIMITIVES_PER_STACK - len(primitive_ids))
    for pid in slots:
        if not (0 <= pid <= 31):
            raise ValueError(f"primitive id {pid} out of range 0-31")
    return (slots[0] << 10) | (slots[1] << 5) | slots[2]  # flag bit stays 0


def pack_bubble_node(x: int, y: int) -> int:
    if not (0 <= x <= 127):
        raise ValueError("x offset out of range for 7-bit field (0-127)")
    if not (0 <= y <= 255):
        raise ValueError("y offset out of range for 8-bit field (0-255)")
    return (1 << 15) | (x << 8) | y


def unpack_node(raw: int) -> Node:
    flag = (raw >> 15) & 0x1
    if flag == 0:
        id0 = (raw >> 10) & 0x1F
        id1 = (raw >> 5) & 0x1F
        id2 = raw & 0x1F
        ids = [i for i in (id0, id1, id2) if i != EMPTY_SLOT]
        return Node(kind="STACK", primitive_ids=ids, origin=None, raw_bits=raw)
    else:
        x = (raw >> 8) & 0x7F
        y = raw & 0xFF
        return Node(kind="BUBBLE", primitive_ids=None, origin=(x, y), raw_bits=raw)


class GravityRuleCompilerV2:
    """
    Groups primitives into chunks of up to 3, emits one STACK packet per
    chunk, and emits a BUBBLE link packet between chunks instead of
    reusing one primitive slot as a coordinate carrier.
    """

    def __init__(self, base_x: int = 0):
        self.packets: List[int] = []
        self.trace: List[str] = []
        # Coordinate policy (resolved, Whitepaper Revision 6, Section III.2):
        # X is held constant per compile session -- reserved for a future
        # session/channel identifier rather than being consumed by simple
        # sequential bubble allocation. Y increments by 1 per bubble link,
        # giving 256 bubble hops before Y itself would need to roll over
        # (8-bit Y field).
        self._x = base_x
        self._next_y = 1

    def compile(self, primitive_ids: List[int]) -> List[int]:
        idx = 0
        n = len(primitive_ids)
        current_origin = (0, 0)
        while idx < n:
            chunk = primitive_ids[idx: idx + MAX_PRIMITIVES_PER_STACK]
            packet = pack_stack_node(chunk)
            self.packets.append(packet)
            self.trace.append(
                f"STACK  {chunk} at origin {current_origin} -> 0x{packet:04X}"
            )
            idx += MAX_PRIMITIVES_PER_STACK
            if idx < n:
                x, y = self._next_bubble_coord()
                link = pack_bubble_node(x, y)
                self.packets.append(link)
                self.trace.append(f"BUBBLE link -> new origin ({x},{y}) -> 0x{link:04X}")
                current_origin = (x, y)
        return self.packets

    def _next_bubble_coord(self) -> Tuple[int, int]:
        # Resolved coordinate policy: X held constant (reserved for a
        # future session/channel ID), Y increments per bubble link.
        y = self._next_y
        self._next_y += 1
        return (self._x, y)

    def print_trace(self):
        for line in self.trace:
            print(line)


# --------------------------------------------------------------------------
# v1-style one-primitive-per-packet, for direct comparison
# --------------------------------------------------------------------------

def v1_style_packet_count(primitive_ids: List[int]) -> int:
    """Old behavior: every primitive costs its own packet, regardless of stacking."""
    return len(primitive_ids)


if __name__ == "__main__":
    example_primitives = [5, 12, 9, 3, 7, 21, 2]  # same 7-primitive test case as before

    compiler = GravityRuleCompilerV2()
    packets = compiler.compile(example_primitives)

    print("=== v2 Compilation Trace ===")
    compiler.print_trace()

    print("\n=== Decoded packet stream ===")
    for i, p in enumerate(packets):
        node = unpack_node(p)
        if node.kind == "STACK":
            print(f"Node {i}: 0x{p:04X}  STACK   primitives={node.primitive_ids}")
        else:
            print(f"Node {i}: 0x{p:04X}  BUBBLE  origin={node.origin}")

    v2_packets = len(packets)
    v2_bytes = v2_packets * 2
    v1_packets = v1_style_packet_count(example_primitives)
    v1_bytes = v1_packets * 2

    print(f"\n{'':20}{'v1 (one-per-packet)':>22}{'v2 (packed)':>16}")
    print(f"{'Packets:':20}{v1_packets:>22}{v2_packets:>16}")
    print(f"{'Bytes:':20}{v1_bytes:>22}{v2_bytes:>16}")
    savings = 100 * (1 - v2_bytes / v1_bytes)
    print(f"\nReal measured savings for this input: {savings:.1f}%")
    print("(This number is computed from actual packed packets, not asserted.)")
