# Training the BHT-P text teacher on your RTX 3090 (step by step)

BHT-P is BH text with a predictor: it guesses the next letter, and a right guess costs almost nothing. The **teacher**
is a small network that adds one more guess. It only helps if it has read **much more text** than the 2,400 SMS
training messages: the CPU test showed that a teacher trained on those same messages adds nothing (+0.1%).
So this job is about **data**: give it lots of text that looks like the messages you want to send.

## 1. One-time set-up (same as the picture teacher; skip what you already did)
```
pip install numpy
pip install torch --index-url https://download.pytorch.org/whl/cu121
winget install -e --id BrechtSanders.WinLibs.POSIX.UCRT
```
(gcc builds the small C core `bhtp.c` the first time you run the test.) Check the card: 
`python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` should print
`True NVIDIA GeForce RTX 3090`.

## 2. Collect text (the important part)
Make a folder, for example `D:\texts`, and put `.txt` files in it, **one message per line**:
- **Best:** your own messages. Export your SMS / Discord / WhatsApp chats to text and keep only the message text
  (one per line). This stays on your PC. It is also how a "per-contact profile" would work later.
- **Also good:** any large, chatty English text (subtitles, forum posts, books). 50-500 MB is a good size.
- At least ~10 MB; the trainer warns below that.
- Don't put the SMS test file in the training folder (it would make the test score fake).

## 3. Train (in the 05_bht_text_model folder)
```
cd path\to\05_bht_text_model
python bht_teacher_train.py --data D:\texts --out models\text_teacher.bhtm
```
- Every 2,000 steps it prints bits per letter on held-back lines (lower is better; the SMS coder today is ~2.4).
- At 80% it switches to whole-number rounding, so the saved model gives the same odds on every computer.
- At the end it prints the held-back score in decimals and in whole numbers (they should be close).

Bigger model, once the first one works (about 4x slower to send messages, still fast):
```
python bht_teacher_train.py --data D:\texts --out models\text_teacher_big.bhtm --th 1024 --steps 400000
```
Limits (the C core): `--tl` up to 16 letters of context, `--tl` x `--te` up to 512, `--th` up to 1024.

## 4. Test it
```
python bht_predict_test.py models\text_teacher.bhtm
```
This runs the same SMS test as before and adds a row "BHT-P stream + profile + teacher". Compare it with the row
above it (no teacher). Copy `bht_predict_results.txt` and the last 20 lines the trainer printed into the next chat.

## If something goes wrong
| Message | Fix |
|---|---|
| `PyTorch is not installed` | step 1, the torch line |
| `too big for the C core` | smaller `--tl`, `--te` or `--th` |
| `CUDA out of memory` | `--batch 512` |
| gcc / "could not build" | step 1, the WinLibs line, then reopen Command Prompt |
| Held-back score stuck above 4 | not enough text, or the text is very different from your messages |
