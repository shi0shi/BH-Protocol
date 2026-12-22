# 05_bht_text_model: BHT-P, BH text with a predictor (Oct 21, 2026, night)

The Oct 20 open item: "a small model guesses what comes next; BHT sends 'right' or the fix". BHT-P does that with an
arithmetic coder: each letter is sent as 8 yes/no answers, and a confident right guess costs almost nothing.

## Results in one minute (real SMS test, the same one as 02_prototypes_and_tests/bht_sms)
| Method | bytes per message | bits per letter |
|---|---|---|
| GSM 7-bit (real SMS) | 64.71 | 7.28 |
| BHT v4 nodes, alone | 42.44 | 4.78 |
| BHT stream + profile (best before) | 31.29 | 3.52 |
| **BHT-P, frozen profile (every message decodes on its own)** | **20.96** | **2.36** |
| **BHT-P, stream + profile** | **19.73** | **2.22** |

- Stream mode MUST carry a 1-byte tag: without it, one lost message made the next 180 messages decode as WRONG text;
  with it, 0 wrong (refused until a resend). Frozen mode has no such problem.
- **Fixed Oct 22:** the frozen mode was not fully frozen: its match model kept recording every message, so one lost
  message made 117 of the next 299 decode WRONG. Now the match memory is frozen too: 0 wrong after a loss, and any
  message decodes alone, out of order (new check P7). Cost: frozen went from 20.44 to 20.96 B/msg (the old number was
  quietly leaning on earlier messages).
- A CPU teacher trained on the same 2,400 messages adds nothing (+0.2%). The teacher needs much more text: that is
  the RTX 3090 job (RUN_TEXT_ON_3090.md).
- Fail (honest): fed only BHT's 32,768-word list (no sentences), BHT-P is worse than plain text. It needs real messages.

## Files
| File | What it is |
|---|---|
| `bhtp.c` / `bhtp.py` | The coder (C core, built with gcc on first use) and its Python side |
| `bht_predict_test.py` | The SMS test (with predictions) -> `bht_predict_results.txt` |
| `bht_teacher.py` | Text teacher: CPU trainer (numpy), whole-number network, `.bhtm` files |
| `bht_teacher_train.py` | **RTX 3090 trainer** (PyTorch). Steps: **RUN_TEXT_ON_3090.md** |
| `models/text_teacher_cpu_sms.bhtm` | The small CPU teacher used in the test |
| `sms_ham_spam.tsv` | SMS Spam Collection (UCI, CC BY 4.0); only the "ham" messages are used |

## Next-letter odds (Oct 22)
`m.begin(); m.feed("see you a"); p = m.next_odds()` gives the odds of all 256 possible next bytes (newline = the
message ends) without changing anything. A simulated mind keyboard (not included) uses it to give likely letters
shorter paths.

## Use from Python
```python
import bhtp
sender, receiver = bhtp.Model(), bhtp.Model()
sender.train(past_messages); receiver.train(past_messages)      # the profile (both sides)
sender.learn(False); receiver.learn(False)                      # frozen: every message decodes on its own
data = sender.encode("ok see u at 5")                            # whole bytes
assert receiver.decode(data).decode() == "ok see u at 5"
```
