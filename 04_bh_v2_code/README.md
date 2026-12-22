# 04_bh_v2_code: BH pictures (.bhi v2), BH video (.bhv v1), the teacher, the viewer (Oct 21, 2026)

Everything from the photo tests, combined into real files, plus the RTX 3090 learning program.
Picture of how it fits together: **bh_v2_pipeline.png**. Results: **bhi_quality_results.txt**, **bhv_compare_results.txt**,
**bh_atom_tests_results.txt**. Pictures: **bhi_quality_view.png**.

## Results in one minute (Oct 21)
- **Pictures (.bhi v2):** at the same file size as AVIF 4:4:4, higher average quality in 13 of 15 tests (tied in 2), and it's the only one where no pixel is more than X off. Keeping the same promise costs JPEG 2.2-4.3x and AVIF 1.7-2.8x the bytes. Exact mode: about 4% smaller than WebP lossless.
- **Video (.bhv v1, your phone clips):** BH promise layer on an AV1 base keeps every promise at 0.11-0.29x the bitrate H.264 needs. On the moving clip at X = 12 it uses the same bitrate as plain AV1 at a normal setting, with every sample guaranteed within 12 (plain AV1: worst sample 38 off).
- **Teacher:** CPU-trained ones help only on footage like their training clips; the encoder uses them only when they pay. The RTX 3090 run (RUN_ON_3090.md) is next.

## Added Oct 21, night
- **Survival dial for the base:** `--levels` (one chunk per wavelet level, each with its own check and its own "worst
  pixel if only this much arrived"), `--survive` (= `--levels` + `--strips 64`). One damaged byte: before, the picture
  was refused 100% of the time; now a true picture (stated bound) shows 98% of the time. Cost 0.5-1.9%. `bhi_survival_test.py`.
- **`--smallest`** also tries the BH pixel coder alone at every X: screens 8-42% smaller.
- **Picture library test** (notes §94/§95): `bh_stack_library.py`, `bhi_library_test.py`, libraries in `models/*.bhl`,
  picture `stack_library_samples.png`. Learned beats shapes 14/14, but no gain over .bhi v2 (set aside for photos).
- **BH Atom T4-T7** (`bh_atom_tests2.py`): mode map only on change, crystals, chain length, two protection layers.
- **.bhv change pictures** (FRM2): native change frames may carry a small wavelet picture of the change. `bhv_residual_test.py`.
- **Viewer** plays native .bhv too; rebuild it with `python viewer/build_viewer.py` after changing the decoder.

## Added Oct 22 (morning)
- **Your first RTX 3090 teacher run** worked on clips it never saw (+0.65 dB, never worse; X=12: 2.3% smaller AND +0.53 dB).
  Fixed: the trainer's test (now every test clip, quality and plane, with a table) and its RAM use (reads from disk).
  New: `bh_teacher_eval.py` (re-score a model without training again), `bhv_teacher_worth.py` (BD-rate: "% fewer bits
  for the same picture"). Next steps at the top of RUN_ON_3090.md.
- **Screen mode for .bhi** (screenshots, code, documents, tables; found by itself): block-colour base (most common
  colour per 16x16 / 8x8 block) + match memory in the fix-up layer (`F_MATCH`, `F_MATCH0`, `F_MATCHPX` in bhcore.c).
  On 8 screens: exact files 0.44x of before, 0.33x of PNG, 1.04x of WebP lossless (smaller on 3 of 8); X=8 files 59%
  smaller. Photos untouched. Files using it are version 3 (older readers refuse them). `bhi_screen_test.py`,
  `make_screenshots.py` (real Chromium screenshots in ../testimgs/screens/), `viewer/check_viewer.py` (Python vs
  JavaScript, every pixel: 18 of 18 the same).
- `draw_oct22.py` draws ../00_START_HERE/oct22_results.png.

## What's here
| File | What it is |
|---|---|
| `bhcore.c` / `bhcore.py` | The C core (built automatically with gcc on first use) and its Python wrapper: range coder, pixel/fix-up promise layer, wavelet base, motion search, small integer maps. Whole-number maths only |
| `bhi2.py` | **.bhi v2** picture files: `encode`, `decode`, `info` (also opens old v1 files) |
| `bhv.py` | **.bhv v1** video files: native BH or H.264/AV1 base + BH promise layer; `encode`, `decode`, `info` |
| `bh_grain.py` | Shio grain (blended, strength-matched, no grain in shadows or on shapes), integer-only |
| `bh_teacher_train.py` | **The RTX 3090 trainer** (PyTorch). Step-by-step: **RUN_ON_3090.md** |
| `bh_teacher_cpu.py` | Small teacher trainer for any computer (numpy), same model files |
| `bh_teacher_eval.py`, `bhv_teacher_worth.py` | Re-score a trained teacher; "% fewer bits for the same picture" (Oct 22) |
| `bh_ram_vs_ssd.py` | Speed test: patches from the SSD cache vs from RAM, numpy only (Oct 22); the trainer also has `--where disk/ram/vram` and prints a RUN SUMMARY |
| `bh_teacher_np.py`, `bh_teacher_data.py` | Teacher model file (.bhm), exact integer inference, training-data builder |
| `models/` | Teachers trained here on the CPU (small; the 3090 ones replace them) |
| `viewer/bhi_viewer.html` | **Open .bhi in any browser** (drag and drop, no install). `bhi_decoder.js` = the decoder in JavaScript, checked bit-for-bit against Python |
| `bhi_view.py` / `bhi_view.bat` | Desktop viewer (double-click opener on Windows) and thumbnail maker |
| `bh_os/setup_bh_os.sh` | BH OS v0: makes a Debian/Ubuntu VM open .bhi on double-click, with file-manager thumbnails |
| `bhi_quality_report.py` | .bhi v2 vs JPEG / WebP / AVIF: same size and same promise |
| `bhv_compare.py` | .bhv vs H.264 / AV1 on your phone clips |
| `bh_atom_tests.py` | BH Atom rulebook tests T1-T3 (predictions written first) |
| `bhi_v1_core.c` | The old v1 coder, kept so v1 files still open |
| `selftest.py` | Checks everything works on this computer (run this first) |
| `draw_pipeline.py` | Draws bh_v2_pipeline.png |

## First: check it works on your computer
```
python selftest.py
```
It builds the C core and checks every mode (about 30 seconds). It should end with ALL PASSED.

## Pictures (.bhi v2)
```
python bhi2.py encode photo.png photo.bhi                  exact (bit-for-bit)
python bhi2.py encode photo.png photo.bhi --x 8            every pixel within 8/255 (best base picked automatically)
python bhi2.py encode photo.png photo.bhi --x 16 --grain   + Shio grain, still within 16 (--grain 2 = more texture, bigger)
python bhi2.py encode photo.png photo.bhi --quality 16     base only; the file states the real worst pixel
python bhi2.py encode photo.png photo.bhi --x 8 --strips 64      survival dial: strips that each have their own check
python bhi2.py encode photo.png photo.bhi --x 8 --teacher models\image_teacher.bhm
python bhi2.py decode photo.bhi back.png     python bhi2.py info photo.bhi
```
How it works (each step optional except the last):
1. **Base**: block-free wavelet picture (integer 9/7 lifting, YCoCg colour, context coder that also looks at the coarser
   band and at brightness). No 8x8 grid, so nothing to deblock.
2. **Teacher**: learned clean-up filter, used only if it makes the file smaller or the picture clearly better.
3. **Grain**: Shio grain, added before the promise check, so it can never push a pixel past X. The file says
   "texture synthesized".
4. **Fix-up**: every pixel more than X off is fixed (steps of 2X+1). Colour bond (red and blue lean on green, kept only
   when it pays), 8x8 skip flags (dark matter), strips.
With no base, step 4 alone is the exact / small-X coder: 8 guessers blended by how well each did nearby, bias
correction, "subtract green" colour bond.

## Video (.bhv v1)
```
python bhv.py encode clip.mp4 clip.bhv --x 12 --size 640x360                 native BH
python bhv.py encode clip.mp4 clip.bhv --x 12 --size 640x360 --base h264     H.264 base + BH promise
python bhv.py encode clip.mp4 clip.bhv --x 12 --size 640x360 --base h264 --teacher models\video_teacher.bhm
python bhv.py decode clip.bhv back.mp4
```
Promise = every Y, U and V sample (the phone's own colour format) within X. Native: wavelet keyframe every 30 frames
(the core) + motion-copied changes (half-pixel, 16x16 blocks) + fix-ups; unchanged blocks cost one flag (dark matter).
Wrapped: H.264 or AV1 gives a great average picture; BH patches only the samples that break the promise.

## Needs
Python 3.10+, numpy, Pillow, gcc (any computer); ffmpeg for video; scikit-image only for the report scripts;
PyTorch + an NVIDIA GPU only for bh_teacher_train.py.

## Known limits (honest list)
- Screens: WebP lossless is still 16-21% smaller on code and tables (it copies whole pixel runs and keeps a palette).
- The teacher models in `models/` were trained on 2 CPU cores for minutes. On unseen footage they add almost nothing
  (video +0.05 dB on average); a picture teacher trained on one carpet clip made a different scene worse, which is
  why the encoder only uses a teacher when it pays. The 3090 run with many varied clips is the real test.
- .bhv decoding of wrapped files needs ffmpeg (any standard H.264/AV1 decoder gives the same frames).
- A damaged BASE chunk makes the whole .bhi refuse to open (never wrong). Strips protect only the fix-up layer.
- The desktop viewer (tkinter) was not run here (no screen); the browser viewer was tested.
- Not real-time yet: Python + C, one CPU core.
