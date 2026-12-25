#!/usr/bin/env python3
"""
bht_merge_test.py - Job #2: one BHT dialect, two packings, tested before deciding.

THE MERGED BHT (Rulebooks section 3)
  Every message goes out in one of two MODES; the mode rides as 1 bit in the packet header
  (the same header that already carries the sequence number), so it is not counted below.
    word mode      BHT v4: dictionary words, prefixes, suffixes, letter chunks, Tilde numbers
    template mode  BHT-logs: templates learned on the fly, near match, number + word memory
  The sender builds the message both ways and sends the smaller one.
  Both sides LEARN FROM EVERY MESSAGE, whatever mode it came in: after a message is decoded,
  the receiver runs it silently through the other mode too, so both memories stay in step and
  the sender never has to undo a trial.

TWO PACKINGS of the same merged dialect
  NODES (2-byte)  every choice is written into 5-bit slots, three per 16-bit STACK node
                  (bit 15 = 0). A small value is one slot; 31 = escape (more slots follow).
                  Brand-new words in template mode are spelled with the v4 libraries as whole
                  16-bit nodes at the end of the message. Nothing is adaptive: a value always
                  costs the same, so a flipped bit can only spoil the field it lands in.
  PACKED          the adaptive arithmetic coder ("Morse code"): frequent choices cost a
                  fraction of a bit. Word mode packs v4's nodes with a small learned model
                  (node kind + recently used nodes). Template mode = the existing BHT-logs coder.

TESTS
  1. Size: v4's 8 short messages and 8 telemetry messages (one connection each), and the 4
     Loghub logs, lines 1,001-2,000, cold and with a profile learned from lines 1-1,000.
     Every message is decoded and checked exactly.
  2. Damage: one random bit flipped in a message, nothing checking (what the CRC/seal and
     freeze-and-resend are for): how much of THAT message comes out wrong?
  3. Python decode speed per line (the C version of the packed coder already exists).

Run from this folder:  python3 bht_merge_test.py
Needs: bhg_v3_photo.py, bht_logs.py (02_prototypes_and_tests), bht_codec.py + its library files
(08_bht_text_dialect), and logs/<name>_2k.log from Loghub (github.com/logpai/loghub), e.g.
  git clone --depth 1 --filter=blob:none --sparse https://github.com/logpai/loghub.git
  cd loghub && git sparse-checkout set Linux Apache HDFS OpenSSH   (then copy the *_2k.log files)
"""
import copy
import difflib
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, ".."),                                   # 02_prototypes_and_tests
          os.path.join(HERE, "..", "..", "01_whitepaper_vocab_early_code", "08_bht_text_dialect"),
          os.path.join(HERE, "lib_proto"), os.path.join(HERE, "lib_v4")):
    if os.path.isdir(p):
        sys.path.insert(0, os.path.abspath(p))

from bhg_v3_photo import Coder, Model          # noqa: E402  adaptive arithmetic coder
from bht_logs import BHT                        # noqa: E402  template-mode memory + rules
import bht_codec as V4                          # noqa: E402  word-mode libraries

LOGS = ("Linux", "Apache", "HDFS", "OpenSSH")
MESSAGES = [
    "System alert: critical humidity fluctuation in sector four.",
    "Battery low. Returning to base.",
    "Heart rate normal, temperature slightly elevated.",
    "Sensor offline, please resend the last reading.",
    "Rover moved north twelve meters and stopped near the rock.",
    "Meeting moved to Tuesday at noon.",
    "I am on my way home, see you soon.",
    "Can you send me the updated file before tonight?",
]
TELEMETRY = [
    "Temp 23.5, 24.1, 23.9, 24.4, 24.0, 23.8 C",
    "GPS 34.0522, -118.2437 alt 89.5 m",
    "Battery 87%, voltage 3.71 V, current 0.42 A",
    "Heart rate 72, 74, 71, 75, 73, 72 bpm",
    "Accel x 0.012 y -0.004 z 9.807",
    "Pressure 1013, 1012, 1012, 1011, 1010, 1009, 1009 hPa",
    "Pixel row 120 340 255 128 64 32 16 8",
    "Time 14:32:07, uptime 3600 s",
]


class BadMessage(Exception):
    """The decoder ran off the end of a message or met an impossible value."""


# ---------------------------------------------------------------------------
# NODE PACKING: same calls as the arithmetic Coder, written into 5-bit slots
# ---------------------------------------------------------------------------
def _bits(n):
    return max(1, (n - 1).bit_length())


class NodeCoder:
    """Encode (no args) or decode (nodes=list of 16-bit ints). Same interface as Coder,
    so BHT's template rules run unchanged on top of it."""
    def __init__(self, nodes=None):
        self.decoding = nodes is not None
        self.slots, self.tail = [], []
        if self.decoding:
            self.nodes = nodes
            self.pos = 0
            if not nodes:
                raise BadMessage("empty")
            # the tail count is the first field; read it, then split nodes
            self._all_slots = [s for n in nodes for s in ((n >> 10) & 31, (n >> 5) & 31, n & 31)]
            t = self._read_var()
            if t > len(nodes) - 1:
                raise BadMessage("tail too long")
            self.tail_nodes = nodes[len(nodes) - t:] if t else []
            self._all_slots = self._all_slots[:3 * (len(nodes) - t)]
            for n in nodes[:len(nodes) - t]:
                if n >> 15:                       # slot nodes are always STACK nodes
                    raise BadMessage("slot node with the BUBBLE bit set")
            self.tail_pos = 0

    # ---- slot level ----
    def _put(self, v):
        self.slots.append(v)

    def _get(self):
        if self.pos >= len(self._all_slots):
            raise BadMessage("ran out of slots")
        v = self._all_slots[self.pos]
        self.pos += 1
        return v

    def _write_var(self, v):                      # 0-30 in one slot; 31 = escape + 2 slots (+ more)
        while v >= 31:
            self._put(31)
            v -= 31
            if v < 1024:
                self._put(v >> 5); self._put(v & 31)
                return
            v -= 1024
            self._put(31); self._put(31)          # 31,31 after escape = keep going
        self._put(v)

    def _read_var(self):
        v = 0
        while True:
            s = self._get()
            if s < 31:
                return v + s
            v += 31
            a, b = self._get(), self._get()
            if (a, b) != (31, 31):
                return v + (a << 5 | b)
            v += 1024

    def _write_fixed(self, v, nbits):
        for k in range(-(-nbits // 5) - 1, -1, -1):
            self._put((v >> (5 * k)) & 31)

    def _read_fixed(self, nbits):
        v = 0
        for _ in range(-(-nbits // 5)):
            v = (v << 5) | self._get()
        return v

    # ---- the Coder interface ----
    def symbol(self, model, s=None):
        n = len(model.f)
        if self.decoding:
            s = self._read_var()
            if s >= n:
                raise BadMessage("symbol out of range")
        else:
            self._write_var(s)
        model.update(s)                           # keep model state identical to the packed side
        return s

    def uniform(self, n, v=None):
        if self.decoding:
            v = self._read_fixed(_bits(n))
            if v >= n:
                raise BadMessage("value out of range")
        else:
            self._write_fixed(v, _bits(n))
        return v

    def integer(self, model, v=None):
        z = None if v is None else (2 * v if v >= 0 else -2 * v - 1)
        if self.decoding:
            z = self._read_var()
        else:
            self._write_var(z)
        esc = len(model.f) - 1
        model.update(min(z, esc))
        return z // 2 if z % 2 == 0 else -(z + 1) // 2

    # ---- whole v4 nodes for brand-new words ----
    def v4_word(self, s=None):
        if self.decoding:
            k = self._read_var()
            if self.tail_pos + k > len(self.tail_nodes):
                raise BadMessage("tail overrun")
            ns = self.tail_nodes[self.tail_pos:self.tail_pos + k]
            self.tail_pos += k
            try:
                return V4.decode(ns)
            except Exception as e:                # noqa: BLE001
                raise BadMessage(f"v4 word: {e}")
        ns = V4.encode(s)
        self._write_var(len(ns))
        self.tail.extend(ns)
        return s

    def finish(self):
        body = []
        # the tail count goes first; it is known only now, so build the slot list again
        head = NodeCoder(); head._write_var(len(self.tail))
        slots = head.slots + self.slots
        while len(slots) % 3:
            slots.append(0)
        for i in range(0, len(slots), 3):
            body.append((slots[i] << 10) | (slots[i + 1] << 5) | slots[i + 2])
        return body + self.tail


class NullCoder:
    """Silent learning: runs the encoder's choices (so every model updates exactly as the real
    coder would) and throws the output away. Both sides can do this, since both know the text."""
    decoding = False

    def symbol(self, model, s=None):
        model.update(s)
        return s

    def uniform(self, n, v=None):
        return v

    def integer(self, model, v=None):
        z = 2 * v if v >= 0 else -2 * v - 1
        model.update(min(z, len(model.f) - 1))
        return v

    def v4_word(self, s=None):
        return s


class BHTNodes(BHT):
    """Template mode, node packing. Same templates, near match and memories as BHT-logs, with
    two node-friendly changes:
      * brand-new words are spelled with v4's libraries (whole 16-bit nodes);
      * numbers use ONE slot for "how" (which memory + padding), and a Skip_N run code:
        slot 20+k = "this number and the next k are all the same as last time".
    """
    def literal(self, c, s=None):
        return c.v4_word(s)

    def _num_state(self, key):
        st = self.fields.get(key)
        if st is None:
            st = self.fields[key] = dict(mru=[], mode=Model(10), pad=Model(2), lenm=Model(16))
        return st

    def _plan(self, key, v, L):
        """What the encoder would say for one number: (mode, padded)."""
        mru = self._num_state(key)["mru"]
        if v in mru:
            mode = mru.index(v)
        elif mru and abs(v - mru[0]) < 2000:
            mode = 8
        else:
            mode = 9
        return mode, int(L != len(str(v)))

    def number_n(self, c, key, v=None, L=None, ahead=()):
        enc = not getattr(c, "decoding", False)
        st = self._num_state(key)
        mru = st["mru"]
        if self._run > 0:                                  # inside a Skip_N run: costs nothing
            self._run -= 1
            mode, padded = 0, 0
        else:
            if enc:
                mode, padded = self._plan(key, v, L)
                if (mode, padded) == (0, 0):
                    k = 0
                    for (k2, v2, L2) in ahead:
                        if k < 10 and self._plan(k2, v2, L2) == (0, 0):
                            k += 1
                        else:
                            break
                    code = 20 + k
                else:
                    code = mode * 2 + padded
                _slot(c, code)
            else:
                code = _slot(c)
                if code >= 31:
                    raise BadMessage("bad number code")
            if code >= 20:
                mode, padded, self._run = 0, 0, code - 20
            else:
                mode, padded = code >> 1, code & 1
        if mode < 8:
            if mode >= len(mru):
                raise BadMessage("number memory miss")
            v = mru[mode]
        elif mode == 8:
            v = mru[0] + c.integer(self.m_delta, (v - mru[0]) if enc else None)
        else:
            if enc:
                nb = max(1, -(-v.bit_length() // 5))
                _slot(c, nb)
                for g in range(nb - 1, -1, -1):
                    _slot(c, (v >> (5 * g)) & 31)
            else:
                nb, v = _slot(c), 0
                if not 1 <= nb <= 30:
                    raise BadMessage("bad number size")
                for _ in range(nb):
                    v = (v << 5) | _slot(c)
        nat = len(str(v))
        if padded:
            L = nat + 1 + c.integer(st["lenm"], (L - nat - 1) if enc else None)
        else:
            L = nat
        if v in mru:
            mru.remove(v)
        mru.insert(0, v)
        del mru[8:]
        return v, L

    def line(self, c, text=None):
        """BHT.line with numbers routed through number_n (everything else unchanged)."""
        from bht_logs import shape_of, fill, MARK
        enc = text is not None
        self._run = 0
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
        if sym == 0:
            n = c.integer(self.m_ntok, len(shapes) if enc else None)
            if n < 0 or n > 4000:
                raise BadMessage("bad token count")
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
            if r >= len(self.mtf):
                raise BadMessage("no such template")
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
        fields = []                                        # every number field, in order
        for i, s in enumerate(shp):
            if i not in over:
                for j in range(s.count(MARK)):
                    fields.append(((i, s, j), nums[i][j] if enc else (None, None)))
        got_all, out, fi = [], [], 0
        for i, s in enumerate(shp):
            if i in over:
                out.append(over[i]); continue
            got = []
            for j in range(s.count(MARK)):
                key, (v, L) = fields[fi]
                ahead = [(fk, fv, fL) for fk, (fv, fL) in fields[fi + 1:]] if enc else ()
                got.append(self.number_n(c, key, v, L, ahead))
                fi += 1
            out.append(fill(s, got))
        return " ".join(out)


def _slot(c, v=None):
    """One raw 5-bit slot (NodeCoder), or nothing at all for the silent learner."""
    if isinstance(c, NodeCoder):
        if c.decoding:
            return c._get()
        c._put(v)
    return v


# ---------------------------------------------------------------------------
# WORD MODE, PACKED: v4 nodes through a small learned model
# ---------------------------------------------------------------------------
class WordPacked:
    """Node kind (WORD / CHARS / CONTROL) + a 32-entry recently-used list; anything else is sent
    as its value inside that kind's range. Learns across the whole connection."""
    RANGES = ((0, 0x8000), (0x8000, 0xC000), (0xC000, 0x10000))

    def __init__(self):
        self.m_kind = {}
        self.m_mru = [Model(33) for _ in range(3)]
        self.mru = [[], [], []]
        self.m_len = Model(64)

    @staticmethod
    def kind(n):
        return 0 if n < 0x8000 else (1 if n < 0xC000 else 2)

    def run(self, c, nodes=None):
        enc = nodes is not None
        k = c.integer(self.m_len, len(nodes) if enc else None)
        out, prev = [], 3
        for i in range(k):
            n = nodes[i] if enc else None
            mk = self.m_kind.setdefault(prev, Model(3))
            kd = c.symbol(mk, self.kind(n) if enc else None)
            mru = self.mru[kd]
            sym = c.symbol(self.m_mru[kd], (mru.index(n) if n in mru else 32) if enc else None)
            if sym < 32:
                if sym >= len(mru):
                    raise BadMessage("mru")
                n = mru[sym]
            else:
                lo, hi = self.RANGES[kd]
                n = lo + c.uniform(hi - lo, (n - lo) if enc else None)
            if n in mru:
                mru.remove(n)
            mru.insert(0, n)
            del mru[32:]
            out.append(n)
            prev = kd
        return out


# ---------------------------------------------------------------------------
# A connection: both packings, both modes, try both and keep the smaller
# ---------------------------------------------------------------------------
def node_bytes(nodes):
    return 2 * len(nodes)


class Conn:
    """One side's memory for one packing. Sender and receiver each own one and stay in step."""
    def __init__(self, packing):
        self.packing = packing
        self.tmpl = BHTNodes() if packing == "nodes" else BHT()
        self.word = WordPacked() if packing == "packed" else None

    # template mode
    def enc_template(self, text):
        if self.packing == "nodes":
            c = NodeCoder(); self.tmpl.line(c, text); return c.finish()
        c = Coder(); self.tmpl.line(c, text); return c.finish()

    def dec_template(self, payload):
        if self.packing == "nodes":
            return self.tmpl.line(NodeCoder(list(payload)))
        return self.tmpl.line(Coder(np.unpackbits(np.frombuffer(payload, np.uint8))))

    # word mode
    def enc_word(self, text):
        ns = V4.encode(text)
        if self.packing == "nodes":
            return ns
        c = Coder(); self.word.run(c, ns); return c.finish()

    def dec_word(self, payload):
        if self.packing == "nodes":
            ns = list(payload)
        else:
            ns = self.word.run(Coder(np.unpackbits(np.frombuffer(payload, np.uint8))))
        return V4.decode(ns)

    def learn_word(self, text):
        if self.word is not None:
            self.word.run(NullCoder(), V4.encode(text))

    def learn_template(self, text):
        self.tmpl.line(NullCoder(), text)

    def size(self, payload):
        return node_bytes(payload) if self.packing == "nodes" else len(payload)


def send_session(lines, packing, modes, profile=None):
    """modes: 'word', 'template' or 'merged'. Returns bytes, mode counts, and checks every line."""
    tx = copy.deepcopy(profile[packing]) if profile else Conn(packing)
    rx = copy.deepcopy(profile[packing]) if profile else Conn(packing)
    total, used = 0, {"word": 0, "template": 0}
    for ln in lines:
        cand = {}
        if modes in ("template", "merged"):
            cand["template"] = tx.enc_template(ln)          # this also teaches tx's template memory
        else:
            tx.learn_template(ln)
        if modes in ("word", "merged"):
            wp = tx.enc_word(ln)
            cand["word"] = wp
        if "word" not in cand:
            tx.learn_word(ln)                                 # word memory still learns the line
        mode = min(cand, key=lambda m: (tx.size(cand[m]), m != "word"))
        # ---- receiver ----
        if mode == "template":
            got = rx.dec_template(cand[mode]); rx.learn_word(got)
        else:
            got = rx.dec_word(cand[mode]); rx.learn_template(got)
        assert got == ln, f"round trip failed ({packing}/{mode}): {ln!r} -> {got!r}"
        total += tx.size(cand[mode])
        used[mode] += 1
    return total, used


def make_profile(history):
    prof = {}
    for packing in ("nodes", "packed"):
        c = Conn(packing)
        for ln in history:
            c.learn_template(ln)
            c.learn_word(ln)
        prof[packing] = c
    return prof


def load(name):
    return open(os.path.join(HERE, "logs", f"{name}_2k.log"), "rb").read().decode("latin-1").split("\n")[:2000]


# ---------------------------------------------------------------------------
def test_size():
    print("=== TEST 1: size (bytes; every message decoded and checked exactly) ===")
    print("Old coders: v4 = word mode in nodes (as before); logs = template mode packed (as before).\n")
    hdr = (f"{'set':<22}{'raw':>8} |{'v4 nodes':>9}{'logs pk':>9} |{'tmpl nd':>9}{'MERGED nd':>11} |"
           f"{'word pk':>9}{'MERGED pk':>11} | {'merged nd: word/tmpl msgs':>24}")
    print(hdr); print("-" * len(hdr))
    rows = []
    sets = [("8 short messages", MESSAGES, None), ("8 telemetry messages", TELEMETRY, None)]
    for name in LOGS:
        lines = load(name)
        sets.append((f"{name} cold", lines[1000:], None))
        sets.append((f"{name} + profile", lines[1000:], make_profile(lines[:1000])))
    for label, lines, prof in sets:
        raw = sum(len(l.encode("latin-1", "replace")) for l in lines)
        r = {}
        r["v4"], _ = send_session(lines, "nodes", "word", prof)
        r["logs"], _ = send_session(lines, "packed", "template", prof)
        r["tn"], _ = send_session(lines, "nodes", "template", prof)
        r["mn"], un = send_session(lines, "nodes", "merged", prof)
        r["wp"], _ = send_session(lines, "packed", "word", prof)
        r["mp"], up = send_session(lines, "packed", "merged", prof)
        rows.append((label, raw, r, un, up))
        print(f"{label:<22}{raw:>8,} |{r['v4']:>9,}{r['logs']:>9,} |{r['tn']:>9,}{r['mn']:>11,} |"
              f"{r['wp']:>9,}{r['mp']:>11,} | {un['word']:>11,} / {un['template']:<11,}", flush=True)
    return rows


def flip_test(name="Linux", n=300, seed=7):
    """One random bit flipped per message, nothing checking. Measures damage inside that message."""
    lines = load(name)
    prof = make_profile(lines[:1000])
    rng = random.Random(seed)
    picks = sorted(rng.sample(range(1000, 2000), n))
    res = {}
    for packing in ("nodes", "packed"):
        tx, rx = copy.deepcopy(prof[packing]), copy.deepcopy(prof[packing])
        caught = wrong = same = 0
        damage = []
        for i in range(1000, 2000):
            ln = lines[i]
            pay = tx.enc_template(ln)
            if i in picks:
                if packing == "nodes":
                    bad = list(pay); k = rng.randrange(16 * len(bad)); bad[k // 16] ^= 1 << (k % 16)
                else:
                    b = bytearray(pay); k = rng.randrange(8 * len(b)); b[k // 8] ^= 1 << (k % 8); bad = bytes(b)
                probe = copy.deepcopy(rx.tmpl)
                saved = rx.tmpl; rx.tmpl = probe
                try:
                    got = rx.dec_template(bad)
                except Exception:                     # noqa: BLE001  impossible value = caught
                    got = None
                rx.tmpl = saved
                if got is None:
                    caught += 1
                elif got == ln:
                    same += 1
                else:
                    wrong += 1
                    sm = difflib.SequenceMatcher(None, got, ln)
                    damage.append(1 - sm.ratio())
            rx.dec_template(pay)                      # the real message (as after a resend)
        res[packing] = dict(caught=caught, wrong=wrong, same=same,
                            dmg=float(np.median(damage)) if damage else 0.0,
                            dmg_mean=float(np.mean(damage)) if damage else 0.0,
                            bad_half=sum(d > 0.5 for d in damage))
    return res


def speed_test(name="Linux"):
    lines = load(name)
    prof = make_profile(lines[:1000])
    out = {}
    for packing in ("nodes", "packed"):
        tx, rx = copy.deepcopy(prof[packing]), copy.deepcopy(prof[packing])
        pays = [tx.enc_template(l) for l in lines[1000:]]
        t = time.perf_counter()
        for p in pays:
            rx.dec_template(p)
        out[packing] = (time.perf_counter() - t) / len(pays) * 1e6
    return out


def main():
    t0 = time.time()
    rows = test_size()
    print("\nnd = 2-byte nodes (5-bit slots, 3 per node, whole nodes only). pk = packed (arithmetic coder).")
    print("MERGED = per message, the smaller of word mode and template mode. Mode bit rides in the packet header.\n")
    print("=== TEST 2: one flipped bit per message, nothing checking (Linux log, 300 messages, with profile) ===")
    fr = flip_test()
    for k, v in fr.items():
        print(f"{k:<7} decoder refused it: {v['caught']:>3}   came out the same: {v['same']:>3}   "
              f"came out WRONG: {v['wrong']:>3}   median damage in a wrong line: {100 * v['dmg']:.0f}% "
              f"(mean {100 * v['dmg_mean']:.0f}%)   lines more than half wrong: {v['bad_half']}")
    print("\n=== TEST 3: Python decode time per line, template mode (Linux, with profile) ===")
    sp = speed_test()
    for k, v in sp.items():
        print(f"{k:<7} {v:8.0f} microseconds per line")
    print(f"\ntotal time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
