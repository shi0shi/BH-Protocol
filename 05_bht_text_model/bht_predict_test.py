#!/usr/bin/env python3
"""bht_predict_test.py - job 2 (Oct 21 evening): BHT-P, BH text with a predictor, on the same real SMS test as
bht_sms_test.py (Oct 20), so the numbers compare directly.

DATA: SMS Spam Collection (UCI, CC BY 4.0), the 4,827 "ham" messages. Messages 1-2,400 = training, 2,401-4,827 = test.
Every number is from the TEST messages; every message is decoded back and checked.

WHAT'S COMPARED (bytes per message; each message is whole bytes, like an SMS):
  UTF-8 / GSM 7-bit             plain text / the real SMS standard
  BHT v4 nodes, alone           the 2-byte node coder with the 32,768-word built-in dictionary (Oct 19)
  BHT stream + profile          best BHT so far (bht_logs.py coder; learned from the training texts; Oct 20: 31.3)
  BHT-P word list only          BHT-P that has only read BHT's built-in 32,768-word list (no texts), frozen
  BHT-P profile, frozen         read the training texts once, then frozen: EVERY MESSAGE DECODES ON ITS OWN
  BHT-P stream, cold            learns only from the conversation so far
  BHT-P stream + profile        read the training texts, and keeps learning from the conversation
  BHT-P stream + profile + teacher   + the small learned network (CPU-trained here on the same training texts)
Tags: a real link adds 1 byte per message (a check over a message counter + the text). Without it, a lost message in
stream mode makes both sides' models drift apart and the next messages come out WRONG. Tested below.

PREDICTIONS (written before running the test split):
  P1  BHT-P stream + profile beats BHT stream + profile (31.3 B/msg) by at least 25%.
  P2  BHT-P profile, frozen (every message on its own) also beats BHT stream + profile.
  P3  Stream + profile lands between 2.0 and 3.0 bits per letter: the 1-2 bits goal needs a bigger teacher.
  P4  The CPU teacher (trained on the same 2,400 messages) changes the size by less than 1%.
  P5  BHT-P with only the word list beats BHT v4 nodes alone (42.4 B/msg): both only know the built-in dictionary.
  P6  Stream mode, one message lost, no tag: some later messages are shown WRONG. With the 1-byte tag: 0 shown wrong.
Run: python bht_predict_test.py [teacher.bhtm]   -> bht_predict_results.txt
"""
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bhtp                 # noqa: E402
import bht_teacher as BT    # noqa: E402

BH = HERE.parent
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def gsm_bytes(s):
    basic = set("@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿"
                "abcdefghijklmnopqrstuvwxyzäöñüà")
    ext = set("^{}\\[~]|€\f")
    if all(ch in basic or ch in ext for ch in s):
        return math.ceil(sum(2 if ch in ext else 1 for ch in s) * 7 / 8)
    return len(s.encode("utf-16-le"))


def tag(seq, text_bytes):
    return zlib.crc32(seq.to_bytes(4, "big") + text_bytes) & 0xFF


def session(train, test, profile=True, learn=True, teacher=None, word_list=None):
    """Returns (sizes, seconds). Sender and receiver each keep a model; every message is decoded and checked."""
    t = time.time()
    e, d = bhtp.Model(22, 127, 3), bhtp.Model(22, 127, 3)
    for m in (e, d):
        if teacher is not None:
            m.set_teacher(teacher)
        if word_list:
            m.train(word_list)
        if profile:
            m.train(train)
        m.learn(learn)
    sizes = []
    for x in test:
        b = e.encode(x)
        assert d.decode(b).decode("utf-8") == x, "BHT-P round trip failed"
        sizes.append(len(b))
    return sizes, time.time() - t


def lost_message_test(train, test, k=200, n_after=200):
    """Stream + profile. Message k is lost. Then the next n_after messages: shown wrong / refused / right."""
    e, d = bhtp.Model(22, 127, 3), bhtp.Model(22, 127, 3)
    e.train(train); d.train(train)
    res = {"no tag": [0, 0, 0], "1-byte tag": [0, 0, 0]}
    pk = [(i, e.encode(x)) for i, x in enumerate(test[:k + 1 + n_after])]
    tags = [tag(i, x.encode("utf-8")) for i, x in enumerate(test[:k + 1 + n_after])]
    # receiver with no tag: decodes whatever arrives
    import copy  # noqa: F401
    for i, b in pk:
        if i == k:
            continue                                  # lost on the way
        try:
            got = d.decode(b, maxlen=4096).decode("utf-8", "replace")
        except ValueError:
            got = None
        if i > k:
            right = got == test[i]
            res["no tag"][0 if (got is not None and not right) else (1 if got is None else 2)] += 1
    # receiver WITH the tag: checks counter + text; on a mismatch it refuses (asks for a resend) and stops trusting
    d2 = bhtp.Model(22, 127, 3); d2.train(train)
    expect = 0; broken = False
    for i, b in pk:
        if i == k:
            continue
        try:
            got = d2.decode(b, maxlen=4096)
        except ValueError:
            got = None
        ok = (not broken) and got is not None and tag(expect, got) == tags[i]
        if not ok:
            broken = True            # out of step: refuse everything until a resend / resync (BH: never wrong)
        else:
            expect += 1
        if i > k:
            if ok:
                res["1-byte tag"][2 if got.decode("utf-8", "replace") == test[i] else 0] += 1
            else:
                res["1-byte tag"][1] += 1
    return res


def frozen_alone_test(train, test, k=200, n_after=200, n_alone=200):
    """Oct 22 (added after a bug was found): frozen profile. (1) message k lost, the next n_after decoded as usual;
    (2) n_alone messages each decoded by a FRESH receiver that has seen nothing but the profile."""
    e, d = bhtp.Model(22, 127, 3), bhtp.Model(22, 127, 3)
    for m in (e, d):
        m.train(train); m.learn(False)
    blobs = [e.encode(x) for x in test[:k + 1 + n_after]]
    lost = [0, 0, 0]
    for i, b in enumerate(blobs):
        if i == k:
            continue
        try:
            got = d.decode(b, maxlen=4096).decode("utf-8", "replace")
        except ValueError:
            got = None
        if i > k:
            lost[0 if (got is not None and got != test[i]) else (1 if got is None else 2)] += 1
    alone = [0, 0]
    f = bhtp.Model(22, 127, 3); f.train(train); f.learn(False)
    idx = np.random.default_rng(7).choice(len(test), n_alone, replace=False)
    blobs2 = [(i, e.encode(test[i])) for i in idx]          # the sender has already sent many other messages
    for i, b in reversed(blobs2):                            # received in a different order
        try:
            ok = f.decode(b, maxlen=4096).decode("utf-8", "replace") == test[i]
        except ValueError:
            ok = False
        alone[0 if ok else 1] += 1
    return lost, alone


def main(argv):
    t0 = time.time()
    say(__doc__.split("Run:")[0].strip())
    msgs = BT.read_texts(str(HERE / "sms_ham_spam.tsv"))
    train, test = msgs[:2400], msgs[2400:]
    n = len(test)
    utf = sum(len(m.encode("utf-8")) for m in test)
    res = {}
    res["UTF-8"] = [len(m.encode("utf-8")) for m in test]
    res["GSM 7-bit (real SMS)"] = [gsm_bytes(m) for m in test]
    # the old BHT coders, re-run on the same split
    try:
        sys.path.insert(0, str(BH / "01_whitepaper_vocab_early_code/08_bht_text_dialect"))
        sys.path.insert(0, str(BH / "02_prototypes_and_tests"))
        import copy
        import bht_codec as V4
        from bht_logs import BHT
        from bhg_v3_photo import Coder
        v4 = []
        for m in test:
            nodes = V4.encode(m)
            assert V4.decode(nodes) == m
            v4.append(len(V4.to_bytes(nodes)))
        res["BHT v4 nodes, alone"] = v4
        def as_line(s):
            return s.encode("utf-8").decode("latin-1")
        prof = BHT()
        for ln in train:
            c = Coder(); prof.line(c, as_line(ln)); c.finish()
        enc, dec = copy.deepcopy(prof), copy.deepcopy(prof)
        sz = []
        for m in test:
            c = Coder(); enc.line(c, as_line(m)); b = c.finish()
            assert dec.line(Coder(np.unpackbits(np.frombuffer(b, np.uint8)))) == as_line(m)
            sz.append(len(b))
        res["BHT stream + profile"] = sz
    except Exception as ex:          # the old coders are optional here
        say(f"(old BHT coders not run: {ex})")
    words = [w.strip() for w in open(BH / "01_whitepaper_vocab_early_code/08_bht_text_dialect/bht_dictionary.txt",
                                      encoding="utf-8") if w.strip()]
    timing = {}
    res["BHT-P word list only, frozen"], timing["wl"] = session(train, test, profile=False, learn=False, word_list=words)
    res["BHT-P profile, frozen"], timing["fz"] = session(train, test, profile=True, learn=False)
    res["BHT-P stream, cold"], timing["sc"] = session(train, test, profile=False, learn=True)
    res["BHT-P stream + profile"], timing["sp"] = session(train, test, profile=True, learn=True)
    teacher = None
    tpath = argv[0] if argv else None
    if tpath is None:
        tpath = str(HERE / "models" / "text_teacher_cpu_sms.bhtm")
        if not os.path.exists(tpath):
            os.makedirs(HERE / "models", exist_ok=True)
            say("\n(training the small CPU teacher on the 2,400 training messages...)")
            net = BT.train_numpy(train, 8, 16, 128, epochs=6, log=lambda s: None)
            X, _ = BT.samples(train[:500], 8)
            BT.save_bhtm(tpath, BT.quantize(net, X))
    teacher = BT.load_bhtm(tpath)
    tname = os.path.basename(tpath)
    key_t = f"BHT-P stream + profile + teacher"
    res[key_t], timing["tc"] = session(train, test, profile=True, learn=True, teacher=teacher)

    say(f"\nTEST: {n:,} messages, {utf:,} bytes of UTF-8 (average {utf / n:.1f}). Teacher: {tname} "
        f"(TL={teacher['TL']}, TE={teacher['TE']}, TH={teacher['TH']}).")
    say(f"\n{'Method':42s} {'avg B/msg':>9s} {'bits/letter':>11s} {'vs UTF-8':>9s} {'first 50':>9s}")
    for k, v in res.items():
        s = sum(v)
        say(f"{k:42s} {s / n:9.2f} {8 * s / utf:11.3f} {s / utf:8.2f}x {np.mean(v[:50]):9.1f}")
    say("  (bits/letter = bits per byte of UTF-8 text; a real link adds 1 byte per message for the tag, see below)")
    say(f"  speed: stream + profile {timing['sp']:.1f} s for {n:,} messages (encode + decode + check, C core);"
        f" with the teacher {timing['tc']:.1f} s")

    L = np.array(res["UTF-8"])
    say("\nAverage bytes by message length:")
    for lo, hi in ((0, 30), (30, 80), (80, 160), (160, 10 ** 6)):
        sel = (L >= lo) & (L < hi)
        row = f"  {lo:>3d}-{hi if hi < 10 ** 6 else '':<4} chars ({sel.sum():4d} msgs):"
        for k in ("GSM 7-bit (real SMS)", "BHT stream + profile", "BHT-P profile, frozen", "BHT-P stream + profile"):
            if k in res:
                row += f"  {k.replace(' (real SMS)', '')} {np.array(res[k])[sel].mean():.1f}"
        say(row)

    lost = lost_message_test(train, test)
    say("\nLOST MESSAGE (stream + profile, message 201 lost, the next 200 messages):")
    for k, (wrong, refused, right) in lost.items():
        say(f"  {k:10s}: shown WRONG {wrong:3d} | refused (asks for a resend) {refused:3d} | right {right:3d}")
    flost, falone = frozen_alone_test(train, test)
    say(f"  frozen profile, same loss, no tag: shown WRONG {flost[0]:3d} | refused {flost[1]:3d} | right {flost[2]:3d}")
    say(f"  frozen profile, {sum(falone)} messages each decoded ALONE by a fresh receiver, out of order: "
        f"right {falone[0]}, wrong {falone[1]}")
    say("  (Oct 22 fix: before, the frozen mode's match model kept recording every message, so frozen messages leaned on"
        " earlier ones; one lost message made 117 of the next 299 decode WRONG. Now the match memory is frozen too.)")

    c = {k: sum(v) / n for k, v in res.items()}
    old = c.get("BHT stream + profile", 31.3)
    v4 = c.get("BHT v4 nodes, alone", 42.4)
    say("\nVERDICTS")
    say(f"  P1 stream + profile >= 25% smaller than BHT stream + profile: "
        f"{'PASS' if c['BHT-P stream + profile'] <= 0.75 * old else 'FAIL'} ({c['BHT-P stream + profile']:.2f} vs {old:.2f} B/msg, "
        f"{100 * (1 - c['BHT-P stream + profile'] / old):.0f}% smaller)")
    say(f"  P2 frozen (every message alone) also beats BHT stream + profile: "
        f"{'PASS' if c['BHT-P profile, frozen'] < old else 'FAIL'} ({c['BHT-P profile, frozen']:.2f} vs {old:.2f})")
    bpl = 8 * sum(res["BHT-P stream + profile"]) / utf
    say(f"  P3 stream + profile between 2.0 and 3.0 bits/letter: {'PASS' if 2.0 <= bpl <= 3.0 else 'FAIL'} ({bpl:.3f})")
    dt = 100 * (c[key_t] / c["BHT-P stream + profile"] - 1)
    say(f"  P4 CPU teacher changes the size by less than 1%: {'PASS' if abs(dt) < 1 else 'FAIL'} ({dt:+.2f}%)")
    say(f"  P5 word list only beats BHT v4 nodes alone: {'PASS' if c['BHT-P word list only, frozen'] < v4 else 'FAIL'} "
        f"({c['BHT-P word list only, frozen']:.2f} vs {v4:.2f})")
    ok6 = lost["no tag"][0] > 0 and lost["1-byte tag"][0] == 0
    say(f"  P6 lost message: no tag shows wrong text, the tag shows none: {'PASS' if ok6 else 'FAIL'} "
        f"(no tag {lost['no tag'][0]} wrong, tag {lost['1-byte tag'][0]} wrong)")
    ok7 = flost[0] == 0 and flost[1] == 0 and falone[1] == 0
    say(f"  P7 (added Oct 22, after the bug was found) frozen: a lost message breaks nothing, any message decodes alone: "
        f"{'PASS' if ok7 else 'FAIL'} (after a loss {flost[0]} wrong / {flost[1]} refused; alone {falone[1]} wrong)")
    say(f"\n(total {time.time() - t0:.0f} s)")
    (HERE / "bht_predict_results.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
