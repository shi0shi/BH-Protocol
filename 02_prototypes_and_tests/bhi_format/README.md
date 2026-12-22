# .bhi: BH Image file format, v1 (Oct 21, 2026)

Shio's own picture file. Built and tested; not yet a standard (only these tools can open it).
Picture of how it works: **bhi_format.png**.

## Use (needs Python 3, numpy, Pillow, and gcc, which builds the C core automatically on first run)
```
python bhi.py encode photo.png photo.bhi          # exact: every pixel bit-for-bit
python bhi.py encode photo.png photo.bhi --x 4    # promise: every pixel within 4/255
python bhi.py decode photo.bhi back.png           # back to a normal picture for viewing
python bhi.py info photo.bhi                      # what's inside + checks
```

## Files
- `bhi_core.c`: the pixel coder in C (guess from neighbours, send the miss, colour bond, learning range coder)
- `bhi.py`: the file format (signature, chunks, CRC belt) + command line tool
- `bhi_compare.py` / `bhi_compare_results.txt`: vs PNG, WebP, JPEG
- `examples/`: your carpet frame as .bhi (exact and X=4)

## Results (Oct 21)
- Exact: 15-44% smaller than PNG; about 9% bigger than WebP-lossless.
- Promise X=4: 34-39% of PNG's size. JPEG at the same size had worst pixels off by 10-21.
- Colour bond (red/blue ride on green): 7-21% smaller than without.
- Damage: 300/300 single flipped bits refused, 0 shown wrong; a cut-off file is refused.
- Speed: a 1080p frame in about 0.3 s each way (one CPU core, unoptimized).

## Known cousins (prior art)
Pixel guess from neighbours + near-lossless "never off by X": JPEG-LS (LOCO-I, 1990s). Chunks with CRC: PNG.
Adaptive range coding: LZMA/CABAC family. What's BH's own: the combination with BH's promise label in the
file (PROM chunk), the refuse-don't-guess reader, and the colour bond as BH's bonding rule. Check with the attorney.

## Next
- Close the gap to WebP (better guesser, bias correction, more contexts)
- Video: .bhv using the promise video test (skip / change / fresh blocks) + motion tracking
- Grain "looks-real" mode as a labelled option (never mixed up with promise mode)
- A viewer, so the OS can show .bhi directly without converting to PNG

**Superseded (Oct 21):** .bhi version 2 lives in 04_bh_v2_code (bhi2.py). Version 1 files still open there.
