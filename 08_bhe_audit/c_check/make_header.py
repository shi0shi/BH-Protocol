"""Makes bh_mini8.h: the Uno's own decoder (02_prototypes_and_tests/bh_uno/bh_uno/bh_mini.h) with only its
size constants changed (8 channels, up to 40 nodes per packet). Nothing else in the decoder is touched."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "..", "..", "02_prototypes_and_tests", "bh_uno", "bh_uno", "bh_mini.h")).read()
for old, new in [("#define BH_MAXN 8 ", "#define BH_MAXN 40 "), ("#define BH_NCH 2 ", "#define BH_NCH 8 "),
                 ("static const uint8_t BH_PREDICT[BH_NCH] = { 0, 1 };", "static const uint8_t BH_PREDICT[BH_NCH] = { 0, 0, 0, 0, 0, 0, 0, 0 };")]:
    assert old in src, old
    src = src.replace(old, new)
open(os.path.join(here, "bh_mini8.h"), "w").write(src)
