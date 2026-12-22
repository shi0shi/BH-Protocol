"""
BH Decoder Verification Suite
================================
Runs a batch of scenarios through the encoder/decoder to check that the
actual code does what the spec says it should -- normal cases, edge cases,
and cases that SHOULD fail (invalid input correctly rejected).

This is what's normally called a "test suite" or "unit tests" in software
development -- exactly the kind of automated correctness-check you were
asking for.
"""

import random
from gravity_rule_v2 import pack_stack_node, pack_bubble_node, unpack_node, MAX_PRIMITIVES_PER_STACK

passed = 0
failed = 0


def check(description, condition):
    global passed, failed
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {description}")
    if condition:
        passed += 1
    else:
        failed += 1


print("=" * 60)
print("1. Basic round-trip correctness")
print("=" * 60)

# Single primitive
raw = pack_stack_node([7])
node = unpack_node(raw)
check("Single primitive round-trips correctly", node.primitive_ids == [7])

# Two primitives
raw = pack_stack_node([5, 12])
node = unpack_node(raw)
check("Two-primitive stack round-trips correctly", node.primitive_ids == [5, 12])

# Full three primitives
raw = pack_stack_node([3, 9, 21])
node = unpack_node(raw)
check("Full three-primitive stack round-trips correctly", node.primitive_ids == [3, 9, 21])

print("\n" + "=" * 60)
print("2. Well-formedness constraint (duplicates must be REJECTED)")
print("=" * 60)

try:
    pack_stack_node([5, 5, 12])
    check("Duplicate primitive [5,5,12] correctly rejected", False)
except ValueError:
    check("Duplicate primitive [5,5,12] correctly rejected", True)

try:
    pack_stack_node([9, 9])
    check("Duplicate primitive [9,9] correctly rejected", False)
except ValueError:
    check("Duplicate primitive [9,9] correctly rejected", True)

# Non-duplicate should NOT raise
try:
    pack_stack_node([1, 2, 3])
    check("Non-duplicate [1,2,3] correctly accepted", True)
except ValueError:
    check("Non-duplicate [1,2,3] correctly accepted", False)

print("\n" + "=" * 60)
print("3. Boundary / range checks")
print("=" * 60)

try:
    pack_stack_node([1, 2, 3, 4])
    check("Stack of 4 primitives correctly rejected (exceeds max 3)", False)
except ValueError:
    check("Stack of 4 primitives correctly rejected (exceeds max 3)", True)

try:
    pack_stack_node([32])
    check("Primitive ID 32 correctly rejected (out of 0-31 range)", False)
except ValueError:
    check("Primitive ID 32 correctly rejected (out of 0-31 range)", True)

raw = pack_stack_node([31])
node = unpack_node(raw)
check("Max valid primitive ID (31) round-trips correctly", node.primitive_ids == [31])

print("\n" + "=" * 60)
print("4. Bubble node correctness")
print("=" * 60)

raw = pack_bubble_node(50, 100)
node = unpack_node(raw)
check("Bubble node round-trips correct coordinates", node.origin == (50, 100))

try:
    pack_bubble_node(128, 0)
    check("Bubble X=128 correctly rejected (exceeds 7-bit range)", False)
except ValueError:
    check("Bubble X=128 correctly rejected (exceeds 7-bit range)", True)

try:
    pack_bubble_node(0, 256)
    check("Bubble Y=256 correctly rejected (exceeds 8-bit range)", False)
except ValueError:
    check("Bubble Y=256 correctly rejected (exceeds 8-bit range)", True)

print("\n" + "=" * 60)
print("5. Randomized fuzz test -- 1000 random valid stacks")
print("=" * 60)

random.seed(7)
fuzz_failures = 0
for _ in range(1000):
    size = random.randint(1, MAX_PRIMITIVES_PER_STACK)
    ids = random.sample(range(1, 32), size)  # sample() guarantees no duplicates
    raw = pack_stack_node(ids)
    node = unpack_node(raw)
    if node.primitive_ids != ids:
        fuzz_failures += 1

check(f"1000 random valid stacks all round-trip correctly ({fuzz_failures} failures)",
      fuzz_failures == 0)

print("\n" + "=" * 60)
print(f"RESULTS: {passed} passed, {failed} failed")
print("=" * 60)
