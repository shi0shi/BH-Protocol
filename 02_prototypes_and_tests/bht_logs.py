#!/usr/bin/env python3
"""
bht_logs.py - BHT (Black Hole Text) for logs and messages, lossless.

HOW IT WORKS (all learned on the fly, both sides keep the same "connection memory")
  1. TEMPLATE LIBRARY   each line is split into words; numbers inside words are
                        pulled out, leaving a shape ("sshd[#]:"). A line's shape
                        list is its template. New templates are defined once (JIT),
                        then cost only a short code.
  2. NEAR MATCH         a line that differs from a known template in 1-2 words
                        (a hostname, a username) reuses it and just sends those words.
  3. COLUMN MEMORY      each number slot remembers its recent values ("same as last",
                        one of the last 8, a small step, or brand new). Slots in the
                        same column with the same shape share memory, so timestamps
                        are shared across all templates.
  4. WORD MEMORY        words sent before (hostnames, users) cost a short index: each
                        template slot remembers its last 16 words, with a shared
                        256-word cache behind it.
  5. MORSE CODE         an adaptive arithmetic coder turns frequent choices into
                        fewer bits (same coder as the BHG photo codec).

Two ways of sending:
  archive : the whole file in one go (compared with gzip / bzip2 / xz)
  stream  : every line is its own message, decodable the moment it arrives
            (compared with JSON, deflate per message, and WebSocket-style
            "permessage-deflate" that keeps history between messages)

Logs: Loghub sample logs (github.com/logpai/loghub), 2,000 lines each.
Needs bhg_v3_photo.py in the same folder (for the coder).
Run: python3 bht_logs.py
"""
import bz2
import csv
import gzip
import json
import lzma
import re
import time
import zlib

import numpy as np

from bhg_v3_photo import Coder, Model

DIG = re.compile(r"\d+")
MARK = "\x01"

def shape_of(tok):
    return DIG.sub(MARK, tok), [(int(m.group()), len(m.group())) for m in DIG.finditer(tok)]

def fill(shape, nums):
    it = iter(nums)
    return re.sub(MARK, lambda _: (lambda v, L: str(v).zfill(L))(*next(it)), shape)

class BHT:
    """Shared state. Encoder and decoder each own one and stay in step."""
    def __init__(self):
        self.templates, self.mtf, self.buckets = [], [], {}
        self.prev_t = -1
        self.m_tmpl = {}
        self.fields = {}
        self.smru, self.words = [], {}
        self.m_str, self.m_slen = Model(257), Model(64)
        self.m_byte = {}
        self.m_ntok, self.m_nover = Model(64), Model(3)
        self.m_delta, self.m_digits = Model(64), Model(32)

    # ---------- strings (words) ----------
    def string(self, c, s=None):
        enc = s is not None
        sym = c.symbol(self.m_str, (self.smru.index(s) if s in self.smru else 256) if enc else None)
        if sym < 256:
            s = self.smru[sym]
        else:
            s = self.literal(c, s)
        if s in self.smru:
            self.smru.remove(s)
        self.smru.insert(0, s)
        del self.smru[256:]
        return s

    def slot_word(self, c, key, w=None):
        """Word memory per template slot (column memory for words); falls back to the shared cache."""
        enc = w is not None
        st = self.words.get(key)
        if st is None:
            st = self.words[key] = dict(mru=[], model=Model(17))
        mru = st["mru"]
        sym = c.symbol(st["model"], (mru.index(w) if w in mru else 16) if enc else None)
        w = mru[sym] if sym < 16 else self.string(c, w)
        if w in mru:
            mru.remove(w)
        mru.insert(0, w)
        del mru[16:]
        return w

    def literal(self, c, s=None):
        """A brand-new word, letter by letter (each letter's odds depend on the one before)."""
        enc = s is not None
        b = s.encode("latin-1") if enc else None
        n = c.integer(self.m_slen, len(b) if enc else None)
        out, prev = bytearray(), 0
        for i in range(n):
            m = self.m_byte.setdefault(prev, Model(256))
            x = c.symbol(m, b[i] if enc else None)
            out.append(x); prev = x
        return out.decode("latin-1")

    # ---------- numbers ----------
    def number(self, c, key, v=None, L=None):
        enc = v is not None
        st = self.fields.get(key)
        if st is None:
            st = self.fields[key] = dict(mru=[], mode=Model(10), pad=Model(2), lenm=Model(16))
        mru = st["mru"]
        if enc:
            if v in mru:
                mode = mru.index(v)
            elif mru and abs(v - mru[0]) < 2000:
                mode = 8
            else:
                mode = 9
        mode = c.symbol(st["mode"], mode if enc else None)
        if mode < 8:
            v = mru[mode]
        elif mode == 8:
            v = mru[0] + c.integer(self.m_delta, (v - mru[0]) if enc else None)
        else:
            if enc:
                s = str(v)
                c.symbol(self.m_digits, len(s) - 1)
            else:
                D = c.symbol(self.m_digits) + 1
            n = len(str(v)) if enc else D
            groups = -(-n // 4)
            s = str(v).zfill(groups * 4) if enc else ""
            out = ""
            for g in range(groups):
                out += str(c.uniform(10000, int(s[g * 4:g * 4 + 4]) if enc else None)).zfill(4)
            v = int(out)
        nat = len(str(v))
        padded = c.symbol(st["pad"], int(L != nat) if enc else None)
        if padded:
            L = nat + 1 + c.symbol(st["lenm"], (L - nat - 1) if enc else None)
        else:
            L = nat
        if v in mru:
            mru.remove(v)
        mru.insert(0, v)
        del mru[8:]
        return v, L

    # ---------- one line ----------
    def line(self, c, text=None):
        enc = text is not None
        if enc:
            toks = text.split(" ")
            shapes, nums = zip(*[shape_of(t) for t in toks]) if toks else ((), ())
            shapes = tuple(shapes)
            tid, over = self._match(shapes)
        m = self.m_tmpl.setdefault(self.prev_t, Model(64))
        if enc:
            if tid is None:
                sym = 0
            else:
                r = self.mtf.index(tid)
                sym = r + 1 if r < 62 else 63
        sym = c.symbol(m, sym if enc else None)
        if sym == 0:                                       # brand-new template
            n = c.integer(self.m_ntok, len(shapes) if enc else None)
            shp = tuple(self.string(c, shapes[i] if enc else None) for i in range(n))
            tid = len(self.templates)
            self.templates.append(shp)
            self.buckets.setdefault(n, []).append(tid)
            self.mtf.insert(0, tid)
            over = {}
        else:
            if sym == 63:
                r = c.uniform(len(self.mtf), self.mtf.index(tid) if enc else None)
            else:
                r = sym - 1
            tid = self.mtf[r]
            self.mtf.insert(0, self.mtf.pop(r))
            shp = self.templates[tid]
            k = c.symbol(self.m_nover, len(over) if enc else None)
            if not enc:
                over = {}
            pos_list = sorted(over) if enc else []
            for i in range(k):
                p = c.uniform(len(shp), pos_list[i] if enc else None)
                over[p] = self.slot_word(c, (tid, p), toks[p] if enc else None)
        self.prev_t = tid
        out = []
        for i, s in enumerate(shp):
            if i in over:
                out.append(over[i]); continue
            k = s.count(MARK)
            got = []
            for j in range(k):
                v, L = (nums[i][j] if enc else (None, None))
                got.append(self.number(c, (i, s, j), v, L))
            out.append(fill(s, got))
        return " ".join(out)

    def _match(self, shapes):
        n = len(shapes)
        best, best_d = None, None
        for tid in self.buckets.get(n, []):
            t = self.templates[tid]
            d = [i for i in range(n) if t[i] != shapes[i]]
            if not d:
                return tid, {}
            if len(d) <= 2 and n >= 4 and (best_d is None or len(d) < len(best_d)):
                best, best_d = tid, d
        if best is None:
            return None, {}
        return best, {i: None for i in best_d}

def encode_archive(lines):
    st, c = BHT(), Coder()
    for ln in lines:
        assert st.line(c, ln) == ln
    return c.finish()

def decode_archive(data, n):
    st, c = BHT(), Coder(np.unpackbits(np.frombuffer(data, np.uint8)))
    return [st.line(c) for _ in range(n)]

def encode_stream(lines):
    st, msgs = BHT(), []
    for ln in lines:
        c = Coder()
        st.line(c, ln)
        msgs.append(c.finish())
    return msgs

def decode_stream(msgs):
    st = BHT()
    return [st.line(Coder(np.unpackbits(np.frombuffer(m, np.uint8)))) for m in msgs]

# ---------------------------------------------------------------------------
def json_lines(name):
    rows = list(csv.DictReader(open(f"logs/{name}_2k.log_structured.csv", encoding="latin-1")))
    out = []
    for r in rows:
        for k in ("LineId", "EventId", "EventTemplate"):
            r.pop(k, None)
        out.append(json.dumps(r, separators=(",", ":")).encode("latin-1"))
    return out

def main():
    t0 = time.time()
    print("Archive = whole file at once. Stream = each line is its own message, readable on arrival.\n")
    print(f"{'log':<8}{'raw':>9} | {'gzip-9':>8}{'bzip2-9':>9}{'xz-9e':>8}{'BHT':>8}{'BHT vs xz':>10} |"
          f"{'JSON':>9}{'per-msg':>9}{'pm-defl':>9}{'BHT':>8}{'BHT 2B':>8}{'vs pm-defl':>11}")
    for name in ("Linux", "Apache", "HDFS", "OpenSSH"):
        raw = open(f"logs/{name}_2k.log", "rb").read()
        lines = raw.decode("latin-1").split("\n")
        # ---- archive ----
        g = len(gzip.compress(raw, 9))
        bz = len(bz2.compress(raw, 9))
        x = len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME))
        arc = encode_archive(lines)
        assert "\n".join(decode_archive(arc, len(lines))) == raw.decode("latin-1"), "archive round trip failed"
        # ---- stream ----
        msgs = encode_stream(lines)
        assert "\n".join(decode_stream(msgs)) == raw.decode("latin-1"), "stream round trip failed"
        bht_s = sum(len(m) for m in msgs)
        bht_s2 = sum(len(m) + (len(m) & 1) for m in msgs)           # padded to whole 2-byte nodes
        lb = [ln.encode("latin-1") for ln in lines]
        js = sum(len(j) for j in json_lines(name))
        per = sum(len(zlib.compress(b, 9)[2:-4]) for b in lb)        # each message deflated alone
        co = zlib.compressobj(9, zlib.DEFLATED, -15)
        pm = 0
        for b in lb:                                                 # permessage-deflate (WebSocket style)
            out = co.compress(b) + co.flush(zlib.Z_SYNC_FLUSH)
            pm += len(out) - 4
        print(f"{name:<8}{len(raw):>9,} | {g:>8,}{bz:>9,}{x:>8,}{len(arc):>8,}{len(arc) / x:>9.2f}x |"
              f"{js:>9,}{per:>9,}{pm:>9,}{bht_s:>8,}{bht_s2:>8,}{bht_s / pm:>10.2f}x", flush=True)
    print("\nBHT vs xz / vs pm-defl: below 1.00x = BHT smaller. 'BHT 2B' = each message padded to whole 2-byte BH nodes.")
    print("per-msg = each line deflated on its own; pm-defl = deflate that keeps history between messages")
    print("(what WebSockets use). zstd could not be installed here, so it isn't in the table.")
    print(f"total time {time.time() - t0:.0f} s")
    emoji_table()

def emoji_table():
    print("\n=== Emoji: UTF-8 bytes vs a BH emoji library node ===")
    em = [("😂", "tears of joy"), ("❤️", "red heart"), ("👍", "thumbs up"), ("🙏", "folded hands"),
          ("🔥", "fire"), ("🚀", "rocket"), ("👍🏽", "thumbs up + skin tone"), ("🇺🇸", "flag"),
          ("🏳️‍🌈", "rainbow flag"), ("👨‍👩‍👧‍👦", "family (4 people)")]
    print(f"{'emoji':<6}{'name':<24}{'code points':>12}{'UTF-8':>7}{'BH node':>9}")
    for e, n in em:
        print(f"{e:<6}{n:<24}{len(e):>12}{len(e.encode()):>6}B{2:>8}B")
    print("BH node = one 2-byte STACK node: slot 1 = 'emoji library' code, slots 2+3 = a 10-bit index\n"
          "(top 1,024 emoji). The rest of the ~3,800 standard emoji take 4 bytes (Tilde + page node).")

if __name__ == "__main__":
    main()
