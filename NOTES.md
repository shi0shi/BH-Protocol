# Master notes
A short public history. Dates are 2026.

## How it went
1. **The idea:** a non-phonetic shape language, then using it to shrink machine messages (vocabulary and whitepaper drafts).
2. **Prototypes:** 16-bit nodes, a receiver on an Arduino Uno, a phone "swarm" demo.
3. **The never-wrong rule** became the core: refuse, resend, or show a range.
4. **Fair tests (November)** removed the early big claims. "74% smaller than CBOR" was unfair, because CBOR got no shared dictionary.
5. **Pictures, video, text:** `.bhi`, `.bhv`, BHT-P.
6. **December:** lean command mode, fan telemetry test, smart silence, prediction library.
7. **Dec 25:** published, got first outside feedback (use the zstd package, not ctypes), reran the log test on Windows with the same results, added a stricter speed test.

## What flopped
- Original command grammar: 40-60% bigger than a fair CBOR.
- Stacking every error-correction layer: 0 wrong, but lost 32% of commands on the worst link.
- Reed-Solomon with no check: ran some wrong commands.
- Lean without a count: accepted 14.7% of cut-off packets.
- Text stream mode with no tag: one lost message garbled the next 180.
- Beating CCSDS 121 on space telemetry: no.

## Where it stands
A research sandbox. No clear commercial edge over free tools in most areas. Text logs are the most interesting lead.

## To do, if anyone feels like it
- [ ] Run `speed/run_speed.py` and post `speed_results.txt`, wins and losses.
- [ ] Run the fan test on real hardware (`02_prototypes_and_tests/bh_fan/README.md`).
- [ ] Compare BHT with log-specific compressors, and `.bhi` with JPEG-LS and JPEG XL.
- [ ] Get an outside person to rerun the tests.
- [ ] Run wrapped vs bare over the same noisy link to see what the never-wrong layer is worth.
- [ ] `leanc` decoder in C for the Uno.
