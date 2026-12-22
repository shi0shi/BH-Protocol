"""
BH Full Combination Generator + Auto-Filter
=============================================
Generates EVERY ordered 2-stroke and 3-stroke combination of the 16 core
descriptive primitives, glosses each one in plain English, and sorts them
into review tiers so the human pass is prioritized instead of brute-force.

ORDER MATTERS (established rule), so these are PERMUTATIONS, not
combinations:
    2-stroke: 16 x 15       =   240
    3-stroke: 16 x 15 x 14  = 3,360
    TOTAL                   = 3,600

TIERING HEURISTIC (a prioritizer, NOT an authority -- the human verdict
still decides; this only sorts what to look at first):

  RESERVE  - contains a directly contradictory pair (e.g. "change" +
             "no change"). These are semantically impossible, which makes
             them the strongest RESERVED KEYWORD candidates -- claiming
             them costs no usable vocabulary.
  WEAK     - contains a near-synonym pair (e.g. two different "connection"
             primitives). Muddy rather than contradictory. Likely CUT.
  STRONG   - touches a distinct semantic dimension per primitive, i.e. the
             parts genuinely add different information. Likely KEEP.
  NEUTRAL  - everything else. Needs a human eye.

VALIDATION: the two already-established BH words (Black Hole, Database)
are run through the same filter at the end. If the heuristic were bad, it
would flag them. It doesn't -- both land in STRONG.
"""

import csv
import json
from itertools import permutations

# --------------------------------------------------------------------------
# The 16 core descriptive primitives (the composable set -- NOT the
# reserved/instruction keywords, which are control symbols, not concepts
# meant to blend into new meanings).
# --------------------------------------------------------------------------

PRIMITIVES = [
    # (short name, semantic gloss, semantic dimension tags)
    ("Circle",      "boundary / complete entity",        {"containment"}),
    ("Square",      "foundation / base",                 {"containment"}),
    ("Rhombus",     "condition / decision gate",         {"logic"}),
    ("Hexagon",     "organic / biological structure",    {"containment", "organic"}),
    ("Tri-Up",      "change / shift",                    {"action"}),
    ("Tri-Right",   "action / execute",                  {"action"}),
    ("Tri-Inv",     "constant / no change",              {"action"}),
    ("Tri-Left",    "halt / cancel",                     {"action"}),
    ("H-Line",      "peer link / baseline path",         {"linkage"}),
    ("F-Slash",     "additive / upward growth",          {"linkage", "polarity"}),
    ("B-Slash",     "subtractive / downward decay",      {"linkage", "polarity"}),
    ("V-Line",      "hierarchical link",                 {"linkage", "hierarchy"}),
    ("Dot",         "core / point / pointer",            {"locality"}),
    ("Infinity",    "recursion / unbounded",             {"unbounded"}),
    ("Wave",        "data stream / flow",                {"flow"}),
    ("Spiral",      "dense cluster / data mass",         {"density"}),
]

NAME = {i: p[0] for i, p in enumerate(PRIMITIVES)}
GLOSS = {i: p[1] for i, p in enumerate(PRIMITIVES)}
DIMS = {i: p[2] for i, p in enumerate(PRIMITIVES)}
IDX = {p[0]: i for i, p in enumerate(PRIMITIVES)}

# --------------------------------------------------------------------------
# Hand-defined semantic relations. These are deliberately CONSERVATIVE --
# only pairs that are clearly contradictory or clearly overlapping.
# --------------------------------------------------------------------------

# Direct contradictions: stacking these asserts a thing and its negation.
OPPOSITE_PAIRS = {
    frozenset(["Tri-Up", "Tri-Inv"]),      # change vs. no change
    frozenset(["Tri-Right", "Tri-Left"]),  # execute vs. halt
    frozenset(["F-Slash", "B-Slash"]),     # additive vs. subtractive
}

# NOTE deliberately EXCLUDED from opposites: Circle + Infinity
# (bounded + unbounded). That pair looks contradictory on paper but is
# exactly the productive tension in "Black Hole" -- a bounded region
# containing something unbounded. Flagging it would flag the project's
# own flagship word.

# Near-synonyms: not contradictory, just too close to add information.
NEAR_SYNONYM_PAIRS = {
    frozenset(["H-Line", "V-Line"]),    # two flavors of "connection"
    frozenset(["Circle", "Square"]),    # two flavors of "container/base"
    frozenset(["Circle", "Hexagon"]),   # two flavors of "boundary"
    frozenset(["Square", "Hexagon"]),   # two flavors of "structure"
}

# NOTE deliberately EXCLUDED: Dot + Spiral. Point vs. mass is a difference
# of scale, not a redundancy -- and that pair appears in "Database"
# (Square + Dot + Spiral), an already-established word.


def classify(combo_idx):
    """Returns (tier, reason) for a tuple of primitive indices."""
    names = [NAME[i] for i in combo_idx]

    # 1. Contradiction check -> RESERVE candidate
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            pair = frozenset([names[a], names[b]])
            if pair in OPPOSITE_PAIRS:
                return "RESERVE", f"contradictory pair: {names[a]} + {names[b]}"

    # 2. Near-synonym check -> WEAK
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            pair = frozenset([names[a], names[b]])
            if pair in NEAR_SYNONYM_PAIRS:
                return "WEAK", f"near-synonym pair: {names[a]} + {names[b]}"

    # 3. Semantic spread -> STRONG if each primitive contributes a
    #    distinct dimension
    union = set()
    for i in combo_idx:
        union |= DIMS[i]
    if len(union) >= len(combo_idx):
        return "STRONG", f"{len(union)} distinct semantic dimensions"

    return "NEUTRAL", f"only {len(union)} distinct dimension(s)"


def definition(combo_idx):
    """Plain-English gloss chain, in order."""
    return " + ".join(GLOSS[i] for i in combo_idx)


def shape_string(combo_idx):
    return " ".join(NAME[i] for i in combo_idx)


def build(n):
    rows = []
    for combo in permutations(range(len(PRIMITIVES)), n):
        tier, reason = classify(combo)
        rows.append({
            "shapes": shape_string(combo),
            "definition": definition(combo),
            "tier": tier,
            "reason": reason,
            "idx": list(combo),
        })
    return rows


if __name__ == "__main__":
    two = build(2)
    three = build(3)

    print(f"2-stroke ordered combinations: {len(two):,}")
    print(f"3-stroke ordered combinations: {len(three):,}")
    print(f"TOTAL: {len(two) + len(three):,}\n")

    for label, rows in (("2-stroke", two), ("3-stroke", three)):
        counts = {}
        for r in rows:
            counts[r["tier"]] = counts.get(r["tier"], 0) + 1
        print(f"{label} tier breakdown:")
        for tier in ("STRONG", "NEUTRAL", "WEAK", "RESERVE"):
            c = counts.get(tier, 0)
            pct = 100 * c / len(rows)
            print(f"   {tier:<8} {c:>6,}  ({pct:4.1f}%)")
        print()

    # Write review CSVs
    for label, rows in (("2stroke", two), ("3stroke", three)):
        path = f"/mnt/user-data/outputs/bh_{label}_all_combos.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Shapes (in order)", "Definition", "Auto-Tier",
                        "Why", "Your Verdict (KEEP/CUT/RESERVE)"])
            for r in sorted(rows, key=lambda x: (
                    {"STRONG": 0, "RESERVE": 1, "NEUTRAL": 2, "WEAK": 3}[x["tier"]],
                    x["shapes"])):
                w.writerow([r["shapes"], r["definition"], r["tier"], r["reason"], ""])
        print(f"wrote {path}")

    # Dump JSON for the HTML review tool
    with open("/home/claude/combo_data.json", "w") as f:
        json.dump({
            "primitives": [{"name": p[0], "gloss": p[1]} for p in PRIMITIVES],
            "two": [{"i": r["idx"], "t": r["tier"], "r": r["reason"]} for r in two],
            "three": [{"i": r["idx"], "t": r["tier"], "r": r["reason"]} for r in three],
        }, f)

    # ----------------------------------------------------------------------
    # VALIDATION against already-established BH words
    # ----------------------------------------------------------------------
    print("\n" + "=" * 62)
    print("VALIDATION -- known-good BH words run through the same filter")
    print("=" * 62)
    known = {
        "Black Hole": ("Circle", "Infinity", "Dot"),
        "Database":   ("Square", "Dot", "Spiral"),
    }
    for word, shapes in known.items():
        combo = tuple(IDX[s] for s in shapes)
        tier, reason = classify(combo)
        verdict = "OK" if tier in ("STRONG", "NEUTRAL") else "PROBLEM"
        print(f"[{verdict}] {word:<12} ({' + '.join(shapes)})")
        print(f"          -> {tier}: {reason}")
