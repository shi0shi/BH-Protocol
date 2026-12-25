# Results
All from this project's own scripts. Treat them as claims to check. "Smaller" means fewer bytes.

## Text
The SMS table is **BHT-P** (the predictor). The log tests are **BHT** (a different coder).

### SMS (BHT-P)
| SMS messages | bytes/message | bits/letter |
|---|---|---|
| GSM 7-bit | 64.71 | 7.28 |
| BHT stream + profile (older) | 31.29 | 3.52 |
| BHT-P, each message on its own | 20.96 | 2.36 |
| BHT-P, stream + profile | 19.73 | 2.22 |

**Log lines sent one at a time** (BHT with a learned profile vs the best zstd setup, same training lines): 0.19x to 0.55x the size on Linux, Apache, HDFS and OpenSSH samples. Log-specific compressors were not compared. Source: `02_prototypes_and_tests/bht_zstd_results.txt`.

**Rerun by Shio, Dec 25, on Windows** with the `zstandard` Python package: same numbers. BHT + profile vs the best zstd setup: Linux 0.39x, Apache 0.22x, HDFS 0.55x, OpenSSH 0.19x. Output: `02_prototypes_and_tests/bht_zstd_results_windows.txt`.

For a stricter C vs C test (size, speed, memory, logs BHT never saw), run `02_prototypes_and_tests/speed/run_speed.py`.

### Stricter C vs C test (run by Shio on Windows, Dec 25)
One message per line, lines 1001-2000, zstd 1.6.0. "Best zstd" is the smallest of its one-line-at-a-time setups. Full output: `02_prototypes_and_tests/speed/speed_results.txt`.

| Log | BHT bytes | best zstd | BHT / zstd | zstd -19 BULK (all lines at once) |
|---|---|---|---|---|
| Linux | 6,706 | 17,397 | 0.39x | **6,175** |
| Apache | 2,959 | 13,794 | 0.21x | 3,411 |
| HDFS | 22,137 | 39,657 | 0.56x | **21,759** |
| OpenSSH | 3,015 | 15,707 | 0.19x | 4,412 |
| Zookeeper (unseen) | 7,120 | 19,648 | 0.36x | 8,130 |
| Proxifier (unseen) | 11,532 | 23,111 | 0.50x | **11,083** |
| HPC (unseen) | 8,867 | 23,332 | 0.38x | 8,867 (tie) |
| Mac (unseen) | 21,025 | 27,973 | 0.75x | **16,036** |

- **Size, one line at a time:** BHT smaller on all 8.
- **Size, all lines at once:** zstd wins 4, BHT 3, 1 tie.
- **Encode:** BHT is slower than zstd -1 and -3, and about 6-26x faster than zstd -19.
- **Decode:** BHT is about 9-22x slower than the smallest zstd setup.
- **Memory:** BHT used 161-944 KB per side and has no cap on growth. Too big for very small chips.

### Logs in C: BHT vs zstd stream (no trained dictionary), flushed every line
Microseconds per line, encode / decode. From the AI's Linux run; not yet rerun by Shio. Source: `02_prototypes_and_tests/bht_c_results.txt`.

| Log | BHT | zstd level 3 | zstd level 19 |
|---|---|---|---|
| Linux | 4.4 / 3.4 | 1.6 / 0.2 | 57.7 / 0.3 |
| Apache | 2.2 / 1.7 | 1.9 / 0.2 | 49.5 / 0.2 |
| HDFS | 8.3 / 7.2 | 3.4 / 0.5 | 119.9 / 0.9 |
| OpenSSH | 4.6 / 3.5 | 2.7 / 0.4 | 81.2 / 0.5 |

BHT is smaller and encodes much faster than level 19. It is slower than level 3 at encoding, and several times slower than zstd at decoding.

## Sensor data (BHO)
- NASA SMAP, 12-bit: **29% smaller than CBOR, 8% smaller than plain varints**.
- Synthetic: 21% smaller than CBOR.
- **CCSDS 121** (the space standard) is about **2x smaller** than BH on SMAP. The improved BH-R mode is still 6-17% behind.

## Commands (BHE leanc), body bytes vs CBOR
| Mix | leanc | plain varints |
|---|---|---|
| ops | 9% smaller | **16% smaller** |
| switches | 7% smaller | 4% smaller |
| big numbers | 17% smaller | **29% smaller** |

The made-up traffic matters a lot here. Source: `08_bhe_audit/bhe_lean_results.txt`.

## Pictures and video
- `.bhi` at the same file size as AVIF 4:4:4: higher average quality in 13 of 15 tests, tied in 2.
- Keeping the same per-pixel limit costs JPEG 2.2-4.3x and AVIF 1.7-2.8x the bytes. JPEG-LS not compared.
- `.bhv`: keeps the per-sample limit at 0.11-0.29x the bitrate of H.264 forced to the same limit. That is not a mode H.264 is built for.
- Learned "teacher" filter on video, Dec 21 (one clip, CPU model): 1.7% fewer bits over 120 frames, 2.4% over 30. Small.

## Fan telemetry (simulated data only)
- Sending only when the guess is wrong cut bytes about 88%, for BH and CBOR alike. BH stayed about 7% smaller.
- A prediction library cut packets 18% but hardly changed BH's bytes.

## Run on Shio's Windows PC, Dec 21
- `selftest.py`: all passed (video part skipped, ffmpeg not installed).
- Loading training patches from RAM vs SSD: 0.56 ms vs 1.23 ms per batch of 32. If a training step takes 100+ ms, this barely matters.
