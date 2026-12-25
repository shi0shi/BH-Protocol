# Black Hole (BH)

Got bored on shift, made a geometric conlang, and thought "fuck it, let's build a protocol out of shapes." Ended up with a few months of experiments covering tiny command/sensor packets, text logs, pictures, and video, all built around one rule:

**Never show a wrong value. If you aren't sure, say so.**

## What's inside
- 16-bit nodes: `STACK` (three 5-bit slots, 31 = escape) + `BUBBLE` (7-bit X, 8-bit Y)
- `BHO` (sensors/telemetry + Arduino Uno code), `BHT` (logs), `BHT-P` (short text/SMS), `BHI`/`BHV` (bounded-error images/video), `BHE` (`leanc` commands)
- Counters + CRC-16 + refuse/freeze/range instead of guessing on bad packets

## Numbers (including where it loses)
- **Log lines, one at a time (BHT, C vs C):** `0.19x-0.75x` the size of the best one-line `zstd` setup tested, smaller on all 8 logs, including 4 it wasn't developed on.
- **The catch with logs:** about `9-22x` slower than `zstd` to decode, uses `161-944 KB` of memory per side (too big for tiny chips), and if you batch the lines, `zstd` wins 4 logs, BHT wins 3, 1 tie. Log-specific tools not tested yet.
- **SMS (UCI dataset, BHT-P):** `2.22 bits/letter` streamed with a learned profile (`2.36` with each message on its own) vs uncompressed GSM 7-bit's `7.28`.
- **Pictures (`.bhi`, hard per-pixel ±X limit):** JPEG needed `2.2-4.3x` and AVIF `1.7-2.8x` the bytes for the same limit (JPEG-LS/JXL not tested yet).
- **Where it loses:** CCSDS 121 is about `2x` smaller on NASA SMAP space telemetry. Plain varints beat `BHE leanc` on ops and big numbers. The crypto (`BHK`) is unreviewed, so don't use it for anything real.

## Read more
- [WHITEPAPER.md](WHITEPAPER.md): how it works
- [RESULTS.md](RESULTS.md): the full numbers
- [NOTES.md](NOTES.md): what was tried, what flopped, what's next

## Caveat
I'm self-taught and leaned heavily on AI for both code and tests. I've rerun some of them on my own PC, and someone on Discord already caught a `ctypes` problem (thank you!), but nobody has properly audited it. Public domain (The Unlicense): rip it apart, rerun the tests, tell me where it breaks, or just come hang out.

Repo: https://github.com/shi0shi/BH-Protocol
Discord: `shi0shi` (open to feedback, roasting, or literally anything)
