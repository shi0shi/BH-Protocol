# Results
All from this project's own scripts. Treat them as claims to check. "Smaller" means fewer bytes.

## Text (BHT-P)
| SMS messages | bytes/message | bits/letter |
|---|---|---|
| GSM 7-bit | 64.71 | 7.28 |
| BHT stream + profile (older) | 31.29 | 3.52 |
| BHT-P, each message on its own | 20.96 | 2.36 |
| BHT-P, stream + profile | 19.73 | 2.22 |

**Log lines sent one at a time** (BHT with a learned profile vs the best zstd setup, same training lines): 0.19x to 0.55x the size on Linux, Apache, HDFS and OpenSSH samples. Log-specific compressors were not compared. Source: `02_prototypes_and_tests/bht_zstd_results.txt`.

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
