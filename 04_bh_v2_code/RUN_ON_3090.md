# Training the BH teacher on your RTX 3090 (step by step)

## NEW (Oct 22): after your first run
**Your first run (Oct 21 night):** held-back test **+0.65 dB** on average (min +0.40, max +0.94); `.bhv` X = 12:
348 -> 340 kbit/s (2.3% smaller) **and** 44.03 -> 44.56 dB (+0.53 dB). Training gain flat at +0.45 to +0.49 dB over the
last 4,000 steps. What it means:
- It works on footage it never saw, and it never made a test picture worse (the CPU teacher did, by up to 0.8 dB).
- Better *and* smaller at once. On the carpet clips +1 dB costs about 17% more bits, so +0.53 dB is worth about 8-9%
  of bits; with the 2.3% on top, the teacher is worth roughly **10% fewer bits for the same picture** (an estimate:
  measure it on your own test clip with step B below).
- The flat training gain means the small net (width 32, depth 6) is full. A bigger net is the next try (step C).
- **Catch (fixed now):** the old trainer scored only the *first 40 test planes* (your first test clip, at its best
  quality, CRF 18) and encoded only the first test clip. The new trainer spreads the test over every test clip, every
  quality and every plane, prints a table, and encodes up to 5 test clips.
- **RAM (fixed now):** training pictures were held in memory, with every original frame stored 4 times. Now they are
  plain files in `teacher_cache` read straight from disk, originals stored once. Your old cache is converted
  automatically the first time (no re-encoding); after that you can delete the old `.pkl` files in `teacher_cache`.

**A. Re-score the model you already have (no training, about 5-10 minutes):**
```
python bh_teacher_eval.py models\video_teacher.bhm --test D:\bh\test --eval-codec --x 12
```
**B. One number for "better + smaller" (how many % fewer bits for the same picture):**
```
python bhv_teacher_worth.py D:\bh\test\<one test clip>.mp4 --x 12 --teacher models\video_teacher.bhm
```
**C. The bigger run (takes about 9x as long as your first run: 3x the steps, about 3x the work per step; good to leave running while you are at work):**
```
python bh_teacher_train.py --kind video --data D:\bh\train --test D:\bh\test --out models\video_teacher_big.bhm --width 48 --depth 8 --steps 60000 --eval-codec --x 12
```

**Where did my results go?** Everything the teacher programs print is now also saved in `bh_results_log.txt` next to the programs (older runs printed only to the terminal window).

**D. SSD or RAM: which is better? (added Oct 22 after your question)** Two ways to compare, from small to big:
1. *Two minutes, no training:* `python bh_ram_vs_ssd.py` - cuts patches the way the trainer does, from the SSD cache (cold, then warm) and from RAM, and prints milliseconds per batch.
2. *The real thing:* run the same short training three times and compare the `RUN SUMMARY` each prints at the end (it is also appended to `bh_teacher_runlog.txt`, so nothing is forgotten):
```
python bh_teacher_train.py --kind video --data D:\bh\train --test D:\bh\test --steps 3000 --where disk --out models\t_disk.bhm
python bh_teacher_train.py --kind video --data D:\bh\train --test D:\bh\test --steps 3000 --where ram  --out models\t_ram.bhm
python bh_teacher_train.py --kind video --data D:\bh\train --test D:\bh\test --steps 3000 --where vram --out models\t_vram.bhm
```
`disk` = the way it works now (patches read from the NVMe cache), `ram` = all pictures loaded into normal memory first (needs about as much free RAM as the data is big: your run used about 20 GB, so close other programs on 32 GB), `vram` = all pictures copied onto the 3090 (24 GB; only if the data fits, otherwise it warns). All three use the same seed, so the training gain should come out the same; what differs is the time per 1,000 steps, the time spent cutting patches, and the peak RAM.
Expectation (written before the run): a step on the 3090 takes far longer than cutting a batch, so the three modes land within a few percent of each other; RAM or VRAM matter more for the load time and for a server with many jobs than for one training run. If I am wrong, the summary will show it.
Keep `--size 640x360` (the default) unless you also make your .bhv files at 1280x720. Send back: the table the
trainer prints after "held-back test", the `.bhv X=12` lines, and the `.bhm` file (it is small, under 1 MB).
Note: the codec check now prints the PSNR of the whole clip (same as bhv_compare.py); the Oct 21 trainer printed the
average of per-frame PSNRs, which reads a little higher. Compare "with" and "without" from the same run.

---

The teacher is a small learned filter. It cleans up the base picture (H.264 / AV1 frames for video, the wavelet
picture for .bhi) before BH's promise layer checks every pixel. A good teacher gives a better-looking picture **and** a
smaller file (fewer fixes). It can never break the promise: the fix-up layer still checks every pixel against X.

## 1. One-time set-up (Windows)
1. Install **Python 3.11** from python.org. On the first screen tick **"Add python.exe to PATH"**.
2. Open **Command Prompt** (Start, type `cmd`) and run these one at a time:
   ```
   pip install numpy pillow
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   winget install -e --id Gyan.FFmpeg
   winget install -e --id BrechtSanders.WinLibs.POSIX.UCRT
   ```
   (The last two give you ffmpeg, for video, and gcc, which builds the BH C core. Close and reopen Command Prompt after.)
3. Check the graphics card is seen:
   ```
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   It should print `True NVIDIA GeForce RTX 3090`. If it prints False, update the NVIDIA driver and run step 2's torch line again.
4. In the 04_bh_v2_code folder run `python selftest.py`. It should end with **ALL PASSED**.

## 2. Collect clips
- Make two folders, for example `D:\bh\train` and `D:\bh\test`.
- Put **many different clips** in `train` (10-50 clips, 5-30 seconds each): rooms, outside, faces, screens, games, the carpet.
  The CPU test showed why: a teacher trained only on the carpet close-up made a different scene **worse**
  (−0.3 to −0.8 dB). Variety is what makes it work everywhere.
- Put 3-5 clips you did **not** train on in `test`. The scores on these are the honest ones.
- Phone settings: 1080p, 30 fps, "High efficiency video" OFF (plain MP4), same as before.

## 3. Train (in the folder with bh_teacher_train.py)
```
cd path\to\04_bh_v2_code
python bh_teacher_train.py --kind video --data D:\bh\train --test D:\bh\test --out models\video_teacher.bhm --eval-codec --x 12
```
- First it builds training pairs (it runs H.264 on your clips at 4 qualities; this is cached in `teacher_cache`, so
  the second run starts fast).
- Then it trains 20,000 steps. Every 500 steps it prints how much better than "doing nothing" it is, in dB.
- At 80% it switches to "integer-rounded training" so the saved model gives the same pixels on every computer.
- At the end it prints the **held-back test** (clips it never saw) and, with `--eval-codec`, the .bhv size and
  quality with and without the teacher.

Bigger runs (when the first one works):
```
python bh_teacher_train.py --kind video --data D:\bh\train --test D:\bh\test --out models\video_teacher_big.bhm --width 48 --depth 8 --steps 60000 --size 1280x720
```
Width can go up to 48 (above that the exact maths limit is reached). For pictures (.bhi) use `--kind image` with a
folder of photos or clips.

## 4. Use it
```
python bhv.py encode clip.mp4 clip.bhv --x 12 --base h264 --size 640x360 --teacher models\video_teacher.bhm
python bhv.py decode clip.bhv back.mp4
python bhv_compare.py D:\bh\test --teacher models\video_teacher.bhm
```
The encoder makes the video with and without the teacher and keeps the teacher only if it pays. The .bhv stores the
teacher's ID (its SHA-256). Whoever decodes needs the same model file in their `models` folder, otherwise the
decoder refuses (never wrong).

## 5. What to send back
Copy the text the trainer printed (the last 20 lines) and `bhv_compare_results.txt` into the next chat, with the
`.bhm` file. That tells us how much the 3090 teacher really adds.

## If something goes wrong
| Message | Fix |
|---|---|
| `PyTorch is not installed` | step 1.2, the torch line |
| `Could not build the BH C core` | step 1.2, the WinLibs (gcc) line, then reopen Command Prompt |
| `ffmpeg is needed` | step 1.2, the FFmpeg line, then reopen Command Prompt |
| `CUDA out of memory` | add `--batch 16` or `--patch 64` |
| `MemoryError` / the PC slows down while building pairs | should not happen any more (Oct 22: pairs are read from disk); if it does, use fewer `--frames` |
| `WARNING: GPU and CPU integer results differ` | send me the output; that should never happen |
