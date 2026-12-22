# Black Hole (BH): a compression sandbox

A few months of experiments by **Shio**: tiny command and sensor packets, text, pictures, video, and one stubborn rule:

> **Never show a wrong value. If you aren't sure, say so.**

I got bored on my shift and made my own conlang then was like fuck it lets make a protocol with shapes so i did but im uneducated so ai helped a lot no other eyes have been on this so be kind and also yay lets have FUN!!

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

## license
**The Unlicense** (public domain). Do whatever you want with it, zero strings attached. Honor system only: if you actually turn this into something cool, throw a shout-out to `shi0shi` (the original senpai / kami).

## Contact
Discord: `shi0shi`

hit me up if you wanna talk about this, talk about literally anything else, or just come hate on me. i'm open to all of it :D
