# Black Hole (BH): small packets that admit what they don't know

*Shio, December 2026. A description of experiments, not a standard. Not peer reviewed.*

## 1. The idea
BH started as a geometric symbol language (shapes stacked at points) meant to replace wordy formats like JSON. It turned into a set of small binary formats that share two habits:

1. **Don't send what the other side already knows** (shared dictionary, prediction, silence).
2. **Don't act on what you can't verify** (counter, check, refuse, show a range).

## 2. The node
The basic unit is 16 bits.

```
STACK   0 | slot | slot | slot      three 5-bit slots, 0 = empty
BUBBLE  1 | X (7 bits) | Y (8 bits)  a coordinate
```
In the newer formats a slot is mostly a small number: 0-30 fits in one slot, and 31 means "bigger number follows" in 4-bit groups.

## 3. The formats
| Name | For | How |
|---|---|---|
| BHE | Commands | A shared library of commands; arguments packed into slots. Latest variant `leanc` adds a 1-slot count (`08_bhe_audit/bhe_lean_test.py`) |
| BHO | Sensor readings | Keyframes plus changes from a prediction. Runs on an Arduino Uno (`02_prototypes_and_tests/bh_uno/bh_uno/bh_mini.h`) |
| BHT / BHT-P | Logs / short messages | An arithmetic coder driven by a predictor; a good guess costs almost nothing |
| BHI / BHV | Pictures / video | A lossy base plus fix-ups so that no sample is more than X away from the original |
| BHK | Protection | Counter, seal and optional encryption. Experimental, do not rely on it |

A BHO frame:
```
0xB7 | [keyframe:1, counter:7] [dense:1, node count:7] | nodes... | CRC-16
```

## 4. Never wrong
- A packet that fails its check, length or counter is refused.
- After a gap, updates are refused until a keyframe or resend.
- **Silence:** both ends run the same guess. The sender stays quiet while the guess is within ±X. A quiet stretch counts as confirmed only when the next counter number arrives.
- One-way links can add Reed-Solomon, always with a check on top.

"Never wrong" is the design goal, not a proof. CRC-16 can miss damage, and in tests a few damaged packets did get past the CRC.

## 5. What the tests say
See [RESULTS.md](RESULTS.md). Short version:
- **Text logs, one line at a time:** the strongest result against a free compressor (zstd).
- **Pictures with a per-pixel limit:** beat JPEG and AVIF at keeping that limit, but the codec made for that job (JPEG-LS) was not compared.
- **Telemetry:** modestly smaller than CBOR.
- **Commands:** about level; plain variable-length integers are often smaller.
- **Against CCSDS 121 (space telemetry):** BH loses clearly.

## 6. What isn't new
Delta and predictive coding, arithmetic coding, shared dictionaries, CRCs, sequence counters, Reed-Solomon, near-lossless "never off by X" (JPEG-LS), and sensor "dual prediction" all existed long before this. BH is one way of putting them together. No novelty is claimed.

## 7. Limits of the evidence
- The same AI wrote much of both the code and the tests.
- Command libraries and most traffic are made up; the fan test has only run on simulated data.
- Picture and video results come from a handful of images and two phone clips.

## 8. Open questions
Does the never-wrong layer solve a real problem that existing link protocols don't? Does BHT hold up against log-specific compressors? How does `.bhi` do against JPEG-LS and JPEG XL? If you know, open an issue.
