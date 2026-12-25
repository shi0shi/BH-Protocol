# Black Hole (BH): a compression sandbox

A few months of experiments by **Shio**: tiny command and sensor packets, text, pictures, video, and one stubborn rule:

> **Never show a wrong value. If you aren't sure, say so.**

This is a hobby project, not a product or a standard. It was built with heavy AI help (Claude wrote most of the code and tests, Gemini was used for ideas), and **no outside engineer has checked it**. Poke it, break it, tell me what already does it better.

## Start here
| You want | Go to |
|---|---|
| How it works, in one sitting | [WHITEPAPER.md](WHITEPAPER.md) |
| Numbers, including where it loses | [RESULTS.md](RESULTS.md) |
| The story: what was tried, what flopped, what's next | [NOTES.md](NOTES.md) |

## Folders
| Folder | Inside |
|---|---|
| `01_vocabulary`, `01_early_code` | The original shape language and first scripts |
| `02_prototypes_and_tests` | The lab drawer: Arduino Uno code (`bh_uno`), fan telemetry (`bh_fan`), phone swarm, many experiments |
| `04_bh_v2_code` | `.bhi` pictures, `.bhv` video, browser viewer, `bh_os` setup |
| `05_bht_text_model` | BHT-P, the text compressor with a predictor |
| `08_bhe_audit` | Command packets (BHE), fair comparisons, Reed-Solomon, fuzz tests |

Folder numbers have gaps on purpose. The names are kept so scripts can still find each other.

## Quick start
Needs Python 3, numpy and gcc. Some scripts need more (Pillow, ffmpeg, pyserial).
```
cd 04_bh_v2_code && python selftest.py      # pictures, video, model file
cd 08_bhe_audit  && python bhe_ref.py       # command packet round trips and refusals
```

## Not included
Test photos, video clips and third-party datasets are left out, so some benchmarks need you to add your own files. The SMS text test uses the public *SMS Spam Collection* (UCI). Telemetry tests use NASA SMAP and SKAB pump data.

**Do not use this for anything where safety or security matters.** The encryption and seal code is homemade and unreviewed.

## Using it
Public domain under the [Unlicense](LICENSE). Use it for anything. No credit required, though a tag would be nice ;P
