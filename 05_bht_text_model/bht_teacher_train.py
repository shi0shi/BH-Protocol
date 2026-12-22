#!/usr/bin/env python3
"""bht_teacher_train.py - trains the BHT-P text teacher on the RTX 3090 (PyTorch). Step by step: RUN_TEXT_ON_3090.md

The teacher is a small network that guesses the next letter from the last TL letters. It plugs into BHT-P (bhtp.c) as
one more guesser; the mixer only trusts it where it helps. Trained on lots of text it knows English and slang that the
2,400 SMS training messages can't teach. The saved model is WHOLE NUMBERS ONLY (same maths as bht_teacher.py and
bhtp.c), so a phone, a PC and the 3090 all get exactly the same odds.

  python bht_teacher_train.py --data D:\\texts --out models\\text_teacher.bhtm
  python bht_teacher_train.py --data D:\\texts --out models\\text_teacher_big.bhtm --tl 16 --te 32 --th 1024 --steps 400000

--data: a .txt file or a folder of .txt files, one message (or one line of text) per line. Your own exported texts
are the best data (they never leave your PC); public chat/subtitle/book text also works. A .tsv like the SMS file is
read as "label<TAB>text" (spam lines skipped).
Limits of the C core: tl <= 16, tl * te <= 512, th <= 1024.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bht_teacher as BT   # noqa: E402

TERM = 10


def build_corpus(msgs):
    """All messages in one byte array (newline after each) + where each byte's message starts."""
    data, start = [], []
    pos = 0
    for m in msgs:
        b = m.encode("utf-8") + b"\n"
        data.append(np.frombuffer(b, np.uint8))
        start.append(np.full(len(b), pos, np.int64))
        pos += len(b)
    return np.concatenate(data), np.concatenate(start)


def gather(data, start, idx, TL):
    """History for positions idx: the TL bytes before each (newer first), TERM before the message start
    (exactly what BHT-P sees: the history resets to newlines at the start of every message)."""
    k = np.arange(1, TL + 1)
    p = idx[:, None] - k[None, :]
    h = data[np.maximum(p, 0)].astype(np.int64)
    h[p < start[idx][:, None]] = TERM
    return h, data[idx].astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tl", type=int, default=16)
    ap.add_argument("--te", type=int, default=32)
    ap.add_argument("--th", type=int, default=512)
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--qat", type=float, default=0.2, help="last fraction of steps trained with whole-number rounding")
    ap.add_argument("--test", default=os.path.join(HERE, "sms_ham_spam.tsv"))
    a = ap.parse_args()
    if a.tl > 16 or a.tl * a.te > 512 or a.th > 1024:
        sys.exit("too big for the C core: tl <= 16, tl*te <= 512, th <= 1024")
    try:
        import torch
    except ImportError:
        sys.exit("PyTorch is not installed (see RUN_TEXT_ON_3090.md step 1)")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else "  (no GPU found: this will be slow)"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    msgs = BT.read_texts(a.data)
    if not msgs:
        sys.exit("no text found in --data")
    rng = np.random.default_rng(0)
    order = rng.permutation(len(msgs))
    nval = max(200, len(msgs) // 50)
    val = [msgs[i] for i in order[:nval]]
    trn = [msgs[i] for i in order[nval:]]
    data, start = build_corpus(trn)
    vdata, vstart = build_corpus(val)
    mb = len(data) / 1e6
    print(f"text: {len(trn):,} lines, {mb:.1f} MB for training, {len(val):,} lines held back")
    if mb < 10:
        print("NOTE: under 10 MB of text. The teacher learns most from LOTS of varied text; with little text the "
              "BHT-P context guessers already know as much (CPU test: +0.1%).")

    TL, TE, TH = a.tl, a.te, a.th
    torch.manual_seed(0)
    E = torch.nn.Parameter(torch.randn(256, TE, device=dev) * 0.5)
    W1 = torch.nn.Parameter(torch.randn(TH, TL * TE, device=dev) / np.sqrt(TL * TE))
    b1 = torch.nn.Parameter(torch.zeros(TH, device=dev))
    W2 = torch.nn.Parameter(torch.randn(256, TH, device=dev) / np.sqrt(TH))
    b2 = torch.nn.Parameter(torch.zeros(256, device=dev))
    params = [E, W1, b1, W2, b2]
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    LN2 = float(np.log(2.0))

    def rnd(x):                     # round, but let the gradient pass straight through
        return x + (torch.round(x) - x).detach()

    def flo(x):
        return x + (torch.floor(x) - x).detach()

    scales = None

    def logits(Xh, quant):
        if not quant:
            x = E[Xh].reshape(len(Xh), -1)
            h = torch.relu(x @ W1.T + b1)
            return h @ W2.T + b2                                    # nats
        s = scales
        xq = rnd(torch.clamp(E * s["sE"], -127, 127))[Xh].reshape(len(Xh), -1)
        w1 = rnd(torch.clamp(W1 * s["s1"], -127, 127)); bb1 = rnd(b1 * s["sE"] * s["s1"])
        h = torch.clamp(flo((xq @ w1.T + bb1) / 2 ** s["sh1"]), 0, 255)
        w2 = rnd(torch.clamp(W2 * s["s2"], -127, 127)); bb2 = rnd(b2 * s["unit"] * 2 ** s["sh2"])
        lg = flo((h @ w2.T + bb2) / 2 ** s["sh2"])                  # 1/8 bit units, like bhtp.c
        return lg * (LN2 / 8)                                       # back to nats for the loss

    def batch(d, st, n):
        idx = rng.integers(0, len(d), n)
        Xh, Y = gather(d, st, idx, TL)
        return torch.as_tensor(Xh, device=dev), torch.as_tensor(Y, device=dev)

    def evaluate(quant, n=200000):
        with torch.no_grad():
            tot, cnt = 0.0, 0
            for s0 in range(0, min(n, len(vdata)), 8192):
                idx = np.arange(s0, min(s0 + 8192, len(vdata), n))
                Xh, Y = gather(vdata, vstart, idx, TL)
                lg = logits(torch.as_tensor(Xh, device=dev), quant)
                tot += torch.nn.functional.cross_entropy(lg, torch.as_tensor(Y, device=dev), reduction="sum").item()
                cnt += len(idx)
        return tot / cnt / LN2

    def numpy_net():
        n = BT.FloatNet(TL, TE, TH)
        n.E, n.W1, n.b1, n.W2, n.b2 = [p.detach().cpu().numpy().astype(np.float32) for p in params]
        return n

    qat_from = int(a.steps * (1 - a.qat))
    t0 = time.time()
    for step in range(1, a.steps + 1):
        quant = step > qat_from
        if step == qat_from + 1:
            net = numpy_net()
            Xc, _ = gather(data, start, rng.integers(0, len(data), 20000), TL)
            scales = BT.calibrate(net, Xc)
            print(f"step {step}: switching to whole-number rounding (sh1={scales['sh1']}, sh2={scales['sh2']})")
        Xh, Y = batch(data, start, a.batch)
        loss = torch.nn.functional.cross_entropy(logits(Xh, quant), Y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 2000 == 0 or step == a.steps:
            print(f"step {step:7d}/{a.steps}: train {loss.item() / LN2:.3f} bits/letter | held back {evaluate(quant, 50000):.3f}"
                  f"{' (whole numbers)' if quant else ''} | {time.time() - t0:.0f}s", flush=True)

    net = numpy_net()
    if scales is None:
        Xc, _ = gather(data, start, rng.integers(0, len(data), 20000), TL)
        scales = BT.calibrate(net, Xc)
    q = BT.quantize(net, scales=scales)
    mid = BT.save_bhtm(a.out, q)
    Xv, Yv = gather(vdata, vstart, np.arange(min(len(vdata), 100000)), TL)
    print(f"\nsaved {a.out}  (id {mid[:16]}...)")
    print(f"held-back text: float {evaluate(False):.3f} bits/letter, whole numbers (exact, numpy) {BT.int_bits(q, Xv, Yv):.3f}")
    if os.path.exists(a.test):
        print(f"\nNext: python bht_predict_test.py {a.out}   (BHT-P on the SMS test with this teacher)")


if __name__ == "__main__":
    main()
