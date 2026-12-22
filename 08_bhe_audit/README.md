# 08_bhe_audit: is BHE real, how good is it, and Reed-Solomon (Nov 14-15, 2026)

## Nov 16 update: BH vs CCSDS 121 (the deep-space standard), real NASA data
- `ccsds_test.py`: CCSDS 121 Rice coding through **libaec** (the standard open-source library, not written here), every chunk decoded back; BH batches decoded back too.
- **CCSDS 121 is about 2x smaller than BH** on SMAP: 64-row packets 1.32 vs 2.75 bytes per second incl. frame; per-second BH 9.06. Sensor: BH 9.0 vs CCSDS 6.1 bits per row; flags: 6.8 vs 3.8.
- Why: Rice coding picks the number size per block of 8 samples; BH slots are always 5 bits. CCSDS codes an all-zero block almost for free; BH pays a slot per row for "nothing changed".
- **Batching helps BH a lot** (one frame per many rows): 9.06 -> 2.75 bytes per second at 64-row packets, but adds delay.
- **BH-R (built the same day):** a BH telemetry mode using CCSDS's own published tricks inside BH nodes: range-aware keyframes (a flag = 1 bit), one "which channels changed" list per packet (unchanged channels cost ~nothing), Rice blocks of 8 with zero-block runs and pair coding. **Within 6-17% of CCSDS 121** (64 rows: 1.47 vs 1.32 B/s; 256 rows: 1.30 vs 1.22), every packet decoded back. History at 64-row packets: 9.06 (per second) -> 2.75 (batch) -> 1.47 (BH-R). Remaining gap: whole-node padding and the changed-channel list.
- **Meaning for the NASA pitch:** don't claim better compression than CCSDS 121. Pitch BH as the layer around it (never-wrong, commands, seal, tiny chips), carrying CCSDS 121 / Rice-coded data. See whitepaper v8 IV.5a.

## Nov 15 update: Shio's decisions built and tested
- **Decided:** C1-C8 all accepted; BHE commands = **v5 numbers in one continuous stream** (now the default in `bhe_ref.py`); RS-4 + CRC (or seal) + resend as the default; Reed-Solomon across packets for one-way links; Profile Maximum retired; "74% vs CBOR" taken out of the summary.
- **BHO on the Uno got two upgrades** (`bh_mini.h` + `bh_uno_sender.py`):
  - **empty packets:** 0 nodes = "nothing changed, I'm alive" (the counter + CRC prove it's fresh). This was Shio's idea from the Nov 14 chat.
  - **dense mode:** a header bit says "every channel's change, no skips" when that's smaller.
  - Old October packets still decode. **But re-upload the Uno sketch before using the new sender:** the old Uno code refuses empty packets.
  - Uno demo self-test: 0 wrong values, stream 14% smaller (1,461 -> 1,259 bytes).
- **REAL NASA data** (SMAP satellite, `real_telemetry_test.py`, 67,592 packets, the Uno's C decoder checked every value):
  BHO is now **29% smaller than CBOR and 8% smaller than plain varints** (12-bit sensor); 25% and 3% at 16-bit. The October code was 16% smaller than CBOR but lost to varints.
- **Synthetic telemetry:** BHO 21% smaller than CBOR (unchanged from the Nov 14 "option" row, now real Uno code).
- **BHK restart-safe counter, Shio's 93** (`02_prototypes_and_tests/bho_chip/bhk_counter.h`): save the next mark 93 ahead before sending, start from the saved mark after a restart, rotate saves across 64 EEPROM spots. Test (`test_counter.c`): 1,000,000 packets, 656 random power cuts (some mid-save): **0 counter numbers reused**; a deliberately broken version reused 2,778, so the test catches bugs. EEPROM wear: about 4.7 years nonstop at 4 packets/s.
- **Fuzz rerun** with the new defaults: 0 crashes; the Uno C decoder (with empty + dense) under memory checkers: 0 errors, 0 wrong values.
- **Corrections to the Nov 14 chat:** BHK already has ChaCha20 encryption and an 8-byte seal option, and its counter is 48-bit (it never runs out).

Shio asked for "real, undeniable evidence": what in BH is real code and what is estimated, a fair test against CBOR, and the Reed-Solomon test. Everything here was run on Nov 14 and can be run again on any computer (Python 3 + numpy; gcc for the C checks). Picture: **bhe_audit_results.png**.

## 1. What was real and what was estimated (before today)

| Part | Real code that makes and reads real bytes? |
|---|---|
| Node format (STACK / BUBBLE, 2 bytes) | **Real** (gravity_rule_v2.py, 13 tests pass) |
| BHO telemetry codec (oxygen demo) | **Real, runs on your Arduino Uno** (bh_mini.h in C) |
| BHK seal, BHB programs, Hamming + prime + CRC tests | **Real** |
| BHE size numbers (36.8% cold / 72.9% warm vs UTF-8) | **Estimated.** benchmark_corpus.py counts nodes with a rule (known word = 1 node, new word = 4); it never encodes or decodes a message |
| "74% smaller than CBOR" | **Unfair test.** CBOR had to carry every word as text while BH used its shared dictionary |
| A decoder for the full v7 command grammar (Tilde commands, library, envelopes, batches) | **Did not exist** |
| Reed-Solomon (Profile Maximum) | **Estimated** (a formula) |

## 2. What was built today

| File | What it is | Checked how |
|---|---|---|
| `bh_rs.py` | Real Reed-Solomon (fix bad bytes, rebuild missing ones) | Matches a real QR code's check bytes ("HELLO WORLD" 1-M); fixes 100% of the cases it should (13 checks) |
| `bhe_ref.py` | **Strict reference BHE encoder + decoder** for command packets, following v7 | 36,000 packets round-trip exactly; every edge value; 11 kinds of broken packets refused |
| `bh_formats.py` | CBOR, MessagePack, Protobuf (Google's library), plain varints | CBOR: 27 official RFC 8949 vectors; MessagePack: 17 spec vectors; Protobuf: Google's own code |
| `c_check/` | The Uno's own C decoder (bh_mini.h), set to 8 channels | Decodes every telemetry packet in the tests; built with memory checkers for the fuzz test |
| `bhe_rs_test.py` → `bhe_rs_results.txt` | Reed-Solomon next to the Oct 19 Hamming / prime / CRC / seal results | Same packets, same links as Oct 19 (those numbers reproduce) |
| `bhe_fair_test.py` → `bhe_fair_results.txt` | Fair size test | Every format gets the same schema, numbers, tricks and frame |
| `bhe_fuzz_test.py` → `bhe_fuzz_results.txt` | Junk, bit flips, cut packets, memory checks | |
| `draw_audit.py` | Draws the picture from the results files | |

Run order: `python3 bh_rs.py`, `python3 bhe_ref.py`, `python3 bh_formats.py`, then the three tests, then `python3 draw_audit.py`.

## 3. Results in plain words

### Reed-Solomon (it works, and it changes the default)
- **RS-4 + CRC + resend, 16 bytes per 10-byte packet:** 0 wrong commands, 0 lost, on every link. It sent fewer bytes than today's default (Hamming + CRC + resend, 18 B) on every link: 19.1 vs 21.4 B per command on the noisiest one, with about the same number of resends.
- **RS alone (no check) ran 13 wrong commands** per 100,000 on the noisiest link. With too much damage, RS can "fix" a packet into the wrong one. **The CRC or seal on top is still required.**
- **Profile Maximum as written (Hamming + prime + RS, 24 B, no resend):** 0 wrong but **lost 32% of commands** on the noisiest link. Stacking every layer doesn't help; remove it from the spec.
- **One-way links (no resend):** Reed-Solomon *across* packets (4 commands + 2 parity packets) loses about as many commands as "send everything twice" (2.1% vs 1.8%) using 79% of the bytes. With 4 + 4 parity (about the same bytes as sending twice) it lost **0.13% vs 1.8%**, 14x fewer. Cost: the receiver waits for the group of 6 or 8 packets.

### Fair size test (the honest answer to "do we beat CBOR?")
Every format got BH's advantages: a shared schema, the same numbers, the same prediction and keyframes, and a free dense-or-sparse choice for telemetry.

- **Commands (BHE): as written in v7, BHE is 40-60% *bigger* than a fair CBOR; with number slots, 16-23% bigger (on big numbers, between 4% smaller and 9% bigger).** The cost isn't the 5-bit slots: plain 5-bit slots with no grammar are exactly as small as the best byte format (5.16 vs 5.16 bytes per packet on the ops mix; 13% smaller on small numbers, 9% bigger on big ones). The extra bytes come from BHE's grammar: a Tilde on every command, the batch count, and padding each command to a whole node. The "no padding" option brings BHE level with CBOR (+1% ops mix, +8% small numbers, -9% big numbers).
- **Telemetry (BHO):** the Uno code today is **level with CBOR** (+4%). With the same free dense/sparse choice the others got, **BHO is 21% smaller than CBOR, 7% smaller than plain varints, 9% smaller than deflate with a dictionary.** That is close to the 20-30% you remembered. With 3x noisier sensors: 17% smaller than CBOR, level with plain varints.
- **So:** BH's 5-bit slots are a real, small advantage (about 13-16% fewer bytes than whole-byte varints when the numbers are small, like telemetry changes). BH is not 74% smaller than a well-used binary format, and nothing is. Against what most systems actually send (JSON with field names), BH is about 7-10x smaller.

### Fuzz test (does it break?)
- **0 crashes** in 1.5 million junk inputs to the BHE decoders.
- **The Uno's C decoder, with memory checkers on:** 5 MB of junk, 20,000 real frames with 15% of them damaged, and 20,000 frames with junk spliced in between. **0 memory errors, 0 crashes, 0 wrong values accepted.**
- **The "free check" is real but not enough:** with 1 flipped bit and no CRC, BHE as written let 24% of damaged packets through as different valid commands, against 38% for CBOR. BH's grammar catches more errors for free, because its extra structure is also redundancy. That is still far too many, so **a CRC or seal is required.**
- **CRC + grammar together:** 0 wrong out of 150,000 damaged frames. CRC-16 let a few 4-bit errors through (5 in 30,000), and the grammar caught all of them.
- **Cut-short packets:** 0 accepted. The batch count and the argument counts work.

## 4. Gaps in v7 that Claude filled (your call: accept or change)
- **C1 (a real grammar bug):** v7 can't tell `TILDE + library entry` from `TILDE + primitive`, because both are 1-31 in slot 2. Fix used: slot 2 is always a library entry, and the reserved keywords 3-14 *are* library entries 3-14 (same meaning).
- **C2:** BATCH = Crescent (15). `(TILDE, TILDE, n)` isn't allowed because it repeats a primitive.
- **C3:** Envelope trigger = Right Angle (2), with its length in the third slot. External IDs stay 6 bytes AND every envelope states its length.
- **C4:** Page 0 entry 31 is a sub-page (31 x 31 entries in one node).
- **C5 (the big one):** command arguments. v7 only has the exponent slot plus envelopes ("spec" mode, the most expensive). Tested options: Uno number slots (ue), 5-bit varint slots (v5), and a continuous stream with no padding.
- **C6:** Command packets carry STACK nodes only.
- **C7:** The no-repeat rule covers primitive slots only. Number slots may repeat, so a number like 5,5 is legal.
- **C8:** The batch count counts commands, not nodes.

## 5. Suggested next steps
1. Decide C1-C8 (above), then write them into v7.
2. Replace Profile Maximum with **RS-4 + CRC (or seal) + resend** on two-way links, and **RS across packets** on one-way links.
3. **BHO dense mode**: add a dense-or-sparse flag to the Uno code (21% smaller than today).
4. **BHE command packing**: drop the per-command padding (the continuous-stream option).
5. **Remove "74% vs CBOR"** from the whitepaper and use these fair numbers. Lead the pitch with the never-wrong rule, Reed-Solomon results and tiny-chip decoding, with compression as a modest, honest bonus.
6. **Stronger evidence:** run the fair test on real recorded telemetry (e.g. NASA SMAP/MSL or SKAB pump data), not synthetic. Then have a human expert rerun these scripts.

**Limits of today's tests:** the command library and traffic mixes are made up (realistic, but made up); the telemetry is synthetic; Claude wrote both BH's reference codec and the tests. The Uno decoder and Google's Protobuf library are the parts Claude did not write.
