#!/usr/bin/env python3
"""
bht_library.py - does a shared library of common letter groups help BHT?

Fair test (leave-one-out): for each log, the library is learned ONLY from the
other three logs, then BHT is run on the log it has never seen.

Three versions of BHT's "brand-new word" coder:
  plain      letter by letter, odds learned from scratch (current BHT)
  letters    same, but both sides start with letter odds learned from the
             other logs (a shared library of letter statistics only)
  choose     per new word, try "groups" and "plain" and keep the cheaper one
             (one flag; how real codecs pick between options)
  groups     a shared library of 1,024 common letter groups ("tion", "ssh",
             "user", ...) learned with byte-pair merging (BPE, like AI
             tokenizers). A word becomes a few group codes; each fits a
             10-bit index, i.e. one 2-byte BH node holds a group.

Measured on the whole log (2,000 messages) and on just the first 100
messages (a short conversation, where learning from scratch hurts most).

Needs bht_logs.py, bhg_v3_photo.py, and the logs/ folder.
Run: python3 bht_library.py
"""
import time
from collections import Counter

import numpy as np

from bht_logs import BHT, shape_of
from bhg_v3_photo import Coder, Model

NAMES = ("Linux", "Apache", "HDFS", "OpenSSH")
N_GROUPS = 1024

def load(name):
    return open(f"logs/{name}_2k.log", "rb").read().decode("latin-1").split("\n")

def words_of(lines):
    """The kind of strings BHT sends letter by letter: word shapes (digits masked) and raw words."""
    c = Counter()
    for ln in lines:
        for t in ln.split(" "):
            sh, _ = shape_of(t)
            c[sh] += 1
            if sh != t:
                c[t] += 1
    return c

# ---------------------------------------------------------------------------
# Library learning
# ---------------------------------------------------------------------------
def learn_groups(counts, n_merges=N_GROUPS, max_words=3000):
    words = {tuple(w): f for w, f in counts.most_common(max_words) if w}
    vocab = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, f in words.items():
            for a, b in zip(w, w[1:]):
                pairs[a, b] += f
        if not pairs:
            break
        (a, b), f = pairs.most_common(1)[0]
        if f < 2:
            break
        ab = a + b
        vocab.append(ab)
        new = {}
        for w, fw in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    out.append(ab); i += 2
                else:
                    out.append(w[i]); i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + fw
        words = new
    return vocab

def tokenize(s, vset, maxlen):
    out, i = [], 0
    while i < len(s):
        for L in range(min(maxlen, len(s) - i), 0, -1):
            piece = s[i:i + L]
            if L == 1 or piece in vset:
                out.append(piece); i += L
                break
    return out

def prior_model(counts, size, total=6000):
    """An adaptive model that starts from shared odds instead of 'everything equally likely'."""
    m = Model(size)
    c = np.asarray(counts, float)
    if c.sum() > 0:
        m.f = np.maximum(1, np.rint(c / c.sum() * total)).astype(np.int64)
    return m

# ---------------------------------------------------------------------------
# BHT variants
# ---------------------------------------------------------------------------
class BHTLetters(BHT):
    def __init__(self, lib):
        super().__init__()
        self.lib = lib
        self.m_byte = {p: prior_model(row, 256, 2000) for p, row in lib["pairs"].items()}
        self.m_slen = prior_model(lib["lens"], 64, 2000)

class BHTGroups(BHT):
    def __init__(self, lib):
        super().__init__()
        self.lib = lib
        self.m_group = prior_model(lib["gcounts"], len(lib["vocab"]) + 1)

    def literal(self, c, s=None):
        enc = s is not None
        vocab, idx, END = self.lib["vocab"], self.lib["index"], len(self.lib["vocab"])
        toks = [idx[t] for t in tokenize(s, self.lib["vset"], self.lib["maxlen"])] + [END] if enc else None
        out, i = [], 0
        while True:
            t = c.symbol(self.m_group, toks[i] if enc else None)
            i += 1
            if t == END:
                return "".join(out)
            out.append(vocab[t])

def _cost(m, sym):
    return -np.log2(m.f[sym] / m.f.sum())

class BHTChoose(BHTGroups):
    """Per new word: try group coding and letter coding, keep the cheaper (1 flag, odds learned)."""
    def __init__(self, lib):
        super().__init__(lib)
        self.m_way = Model(2)

    def literal(self, c, s=None):
        enc = s is not None
        way = None
        if enc:
            toks = [self.lib["index"][t] for t in tokenize(s, self.lib["vset"], self.lib["maxlen"])]
            g = sum(_cost(self.m_group, t) for t in toks) + _cost(self.m_group, len(self.lib["vocab"]))
            b = s.encode("latin-1")
            z = 2 * len(b)
            l = _cost(self.m_slen, min(z, 63)) + (12 if z >= 63 else 0)
            prev = 0
            for x in b:
                m = self.m_byte.get(prev)
                l += _cost(m, x) if m is not None else 8.0
                prev = x
            way = int(l < g)
        way = c.symbol(self.m_way, way)
        return BHT.literal(self, c, s) if way else BHTGroups.literal(self, c, s)

def build_library(train_lines):
    counts = words_of(train_lines)
    merges = learn_groups(counts)
    vocab = [chr(b) for b in range(256)] + merges
    vset, index = set(vocab), {v: i for i, v in enumerate(vocab)}
    maxlen = max(len(v) for v in vocab)
    gcounts = np.zeros(len(vocab) + 1)
    pairs, lens = {}, np.zeros(64)
    for w, f in counts.items():
        for t in tokenize(w, vset, maxlen):
            gcounts[index[t]] += f
        gcounts[-1] += f
        b = w.encode("latin-1")
        lens[min(2 * len(b), 63)] += f              # length is coded as a signed integer (zigzag)
        prev = 0
        for x in b:
            pairs.setdefault(prev, np.zeros(256))[x] += f
            prev = x
    return dict(vocab=vocab, vset=vset, index=index, maxlen=maxlen, gcounts=gcounts, pairs=pairs, lens=lens,
                merges=merges)

def stream_bytes(make, lines):
    enc, dec = make(), make()
    total = first100 = 0
    for i, ln in enumerate(lines):
        c = Coder()
        assert enc.line(c, ln) == ln
        m = c.finish()
        assert dec.line(Coder(np.unpackbits(np.frombuffer(m, np.uint8)))) == ln, "round trip failed"
        total += len(m)
        if i < 100:
            first100 += len(m)
    return total, first100

def main():
    t0 = time.time()
    logs = {n: load(n) for n in NAMES}
    print("Each library learned only from the OTHER three logs. Sizes = sum of messages (1 message per line).\n")
    print(f"{'':<8}| {'--------- whole log (2,000 messages) ---------':<46} | {'------ first 100 messages ------':<41}")
    print(f"{'log':<8}| {'plain':>8}{'letters':>9}{'groups':>9}{'choose':>9}{'vs plain':>10} | "
          f"{'plain':>7}{'letters':>8}{'groups':>8}{'choose':>8}{'vs plain':>10}")
    for name in NAMES:
        lib = build_library([ln for n in NAMES if n != name for ln in logs[n]])
        res = {}
        for label, make in (("plain", BHT), ("letters", lambda: BHTLetters(lib)), ("groups", lambda: BHTGroups(lib)),
                            ("choose", lambda: BHTChoose(lib))):
            res[label] = stream_bytes(make, logs[name])
        p, l, g, h = res["plain"], res["letters"], res["groups"], res["choose"]
        print(f"{name:<8}| {p[0]:>8,}{l[0]:>9,}{g[0]:>9,}{h[0]:>9,}{h[0] / p[0]:>9.2f}x | "
              f"{p[1]:>7,}{l[1]:>8,}{g[1]:>8,}{h[1]:>8,}{h[1] / p[1]:>9.2f}x", flush=True)
        if name == "OpenSSH":
            sample = [m for m in lib["merges"] if len(m) >= 5 and m.isprintable()][:12]
            print(f"{'':<8}  e.g. groups in that library: {sample}")
    print("\nbelow 1.00x = the library made BHT smaller")
    print(f"total time {time.time() - t0:.0f} s")

if __name__ == "__main__":
    main()
