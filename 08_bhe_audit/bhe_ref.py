#!/usr/bin/env python3
"""
bhe_ref.py - a strict REFERENCE encoder/decoder for BHE command packets (Nov 14, 2026).

Why: until now the BHE size numbers (36.8% / 72.9%) came from a cost model that COUNTS nodes
(benchmark_corpus.py), and no program decoded the full v7 command grammar. This file turns the v7
grammar into real bytes and a real decoder, so BHE can be tested like any other format.

Follows Whitepaper v7 where v7 is settled:
  - 16-bit nodes; STACK = 0 | slot | slot | slot (5-bit slots, 0 = empty), BUBBLE = 1 | X(7) | Y(8)
  - a stack led by TILDE (ID 1) is Imperative (a command)                         (IV.2)
  - STACK(TILDE, library_id, [exponent]) = a library command                     (III.1a)
  - library nesting (a library entry can be a page of further entries)           (III.1)
  - TILDE + envelope trigger + raw block; every envelope states its length       (III.1b, V)
  - Sticky Tilde: STACK(TILDE, BATCH, n) + exactly n commands, ends by count,
    resets every packet, may not run past the packet                             (IV.2a)
  - no repeated primitive inside one stack                                       (IV.3)
  - reserved keywords 1-15 keep their meanings (III.2)

Gaps v7 leaves open, filled HERE as Claude's choices (Shio to accept or change; see README):
  C1  The v7 grammar can't tell "TILDE + library_id" from "TILDE + primitive" (both are 1-31 in slot 2).
      Fix: slot 2 is ALWAYS a library entry. The reserved keywords 3-14 ARE library entries 3-14 on
      page 0 (same meaning), so "TILDE + keyword" and "TILDE + library entry" become one rule.
  C2  BATCH needs an ID: Crescent (15, "cache / hold") = "hold Tilde mode for n commands".
      (TILDE, TILDE, n) is not allowed: it repeats a primitive.
  C3  Envelope trigger = Right Angle (2). Its third slot = the envelope's length in nodes (1-31), so
      an external ID is still 6 bytes (III.1b) AND every envelope states its length (V).
  C4  Page entries: page 0 entry 31 is a page; the next slot picks the entry inside it (31 x 31).
  DECIDED Nov 15 (Shio): C1-C8 accepted; C5 = v5 numbers in one continuous stream ("stream", the default).
  C5  Command arguments. v7 has only the exponent slot (one small value) and the Data Envelope.
      mode "spec":  that, exactly (exponent = value + 1 when one small value fits, else an envelope
                    with each argument as 1/2/4 raw bytes)
      mode "ue":    arguments as 5-bit slot numbers, the code already running on the Uno (bh_mini.h):
                    0-30 = one slot, 31 = "bigger number follows" in 4-bit groups
      mode "v5":    plain 5-bit varint: 4 value bits + 1 "more" bit per slot (0-15 one slot, 16-255 two)
      Each command's arguments start in its own free slots and continue in "data nodes"; the
      library says how many arguments a command takes, so the decoder always knows where it ends.
  C6  Command packets carry STACK nodes only; a BUBBLE in a command packet is refused.
  C7  The no-repeat rule covers primitive slots only (TILDE, entry, BATCH); number slots may repeat.
  C8  A batch's count = number of commands (data nodes and envelopes are not counted).

Run: python3 bhe_ref.py      (self-test: round trips + refusals)
"""
import random
import struct

TILDE, ENVELOPE, BATCH, PAGE = 1, 2, 15, 31


class BHEReject(Exception):
    pass


# ------------------------------------------------------------------ the shared library (both sides have it)
#  (name, address, args)   address = (entry,) on page 0 or (31, sub) on page 31
#  args = [(name, lo, hi)]: lo < 0 means signed
LIBRARY = [
    ("ACK_RESEND", (10,), [("counter", 0, 65535)]),
    ("HEARTBEAT", (27,), []),
    ("REQUEST_TELEMETRY", (23,), [("group", 0, 31)]),
    ("SET_VALVE", (16,), [("valve", 0, 15), ("percent", 0, 100)]),
    ("OPEN_VALVE", (17,), [("valve", 0, 15)]),
    ("CLOSE_VALVE", (18,), [("valve", 0, 15)]),
    ("PUMP_ON", (19,), [("pump", 0, 7)]),
    ("PUMP_OFF", (20,), [("pump", 0, 7)]),
    ("SET_FAN", (21,), [("fan", 0, 7), ("rpm", 0, 6000)]),
    ("SET_HEATER", (22,), [("zone", 0, 7), ("tenths_C", 100, 350)]),
    ("SET_MODE", (24,), [("mode", 0, 7)]),
    ("LIGHTS", (25,), [("zone", 0, 15), ("level", 0, 100)]),
    ("RELAY", (26,), [("relay", 0, 31), ("on", 0, 1)]),
    ("MOVE_ARM", (28,), [("joint", 0, 5), ("degrees", -180, 180)]),
    ("DRIVE", (29,), [("speed_mm_s", -500, 500), ("turn_mrad", -1000, 1000)]),
    ("SET_RATE", (30,), [("sensor", 0, 31), ("hz", 1, 100)]),
    ("OPEN_SOCKET", (3,), [("channel", 0, 31)]),
    ("CLOSE_SOCKET", (4,), [("channel", 0, 31)]),
    ("AWAIT_SYNC", (8,), []),
    ("CHECKSUM_VERIFY", (9,), [("block", 0, 255)]),
    ("ESCALATE", (11,), [("priority", 0, 7)]),
    ("DROP", (12,), [("queue", 0, 15)]),
    ("INTERRUPT", (13,), [("line", 0, 15)]),
    ("BROADCAST", (14,), []),
    ("SCHEDULE_AT", (31, 1), [("time_s", 0, 2**32 - 1), ("cmd_ref", 0, 255)]),
    ("FIRMWARE_CHECK", (31, 2), [("module", 0, 31), ("version", 0, 65535)]),
    ("REBOOT", (31, 3), [("subsystem", 0, 31)]),
    ("SET_CLOCK", (31, 4), [("time_s", 0, 2**32 - 1)]),
    ("LOG_LEVEL", (31, 5), [("level", 0, 7)]),
    ("CALIBRATE", (31, 6), [("sensor", 0, 31), ("offset", -1000, 1000)]),
]
# command number used by every format (most-used first, so CBOR / MessagePack get 1-byte IDs: fair to them)
BY_ID = {i: c for i, c in enumerate(LIBRARY)}
BY_ADDR = {c[1]: i for i, c in enumerate(LIBRARY)}
for _i, (_n, _a, _args) in enumerate(LIBRARY):
    assert _a[0] not in (0, TILDE, ENVELOPE, BATCH) and (_a[0] != PAGE or len(_a) == 2)


def norm(cid, vals):
    """The integers every format carries: unsigned args offset by their minimum; signed stay signed."""
    out = []
    for (name, lo, hi), v in zip(BY_ID[cid][2], vals):
        if not lo <= v <= hi:
            raise ValueError(f"{BY_ID[cid][0]}.{name}={v} out of range")
        out.append(v - lo if lo >= 0 else v)
    return out


def denorm(cid, nums):
    return [n + lo if lo >= 0 else n for (name, lo, hi), n in zip(BY_ID[cid][2], nums)]


def _zz(v):
    return 2 * v if v >= 0 else -2 * v - 1


def _unzz(z):
    return -((z + 1) // 2) if z & 1 else z // 2


# ------------------------------------------------------------------ slot numbers
def put_num(slots, v, mode):
    if mode == "ue":                       # the Uno code (bh_mini.h bh_put_ue)
        if v < 31:
            slots.append(v)
            return
        slots.append(31)
        v -= 31
        while True:
            slots.append((v & 15) | (16 if v >> 4 else 0))
            v >>= 4
            if not v:
                return
    else:                                  # v5: 4 bits + "more" bit
        while True:
            slots.append((v & 15) | (16 if v >> 4 else 0))
            v >>= 4
            if not v:
                return


def get_num(it, mode):
    """it: iterator over slots. Raises BHEReject when the slots run out or the number is absurd."""
    try:
        if mode == "ue":
            v = next(it)
            if v < 31:
                return v
            r = sh = 0
            while True:
                c = next(it)
                if sh > 32:
                    raise BHEReject("number too long")
                r |= (c & 15) << sh
                sh += 4
                if not c & 16:
                    if sh > 4 and (c & 15) == 0:
                        raise BHEReject("number not in shortest form")
                    return 31 + r
        r = sh = 0
        while True:
            c = next(it)
            if sh > 32:
                raise BHEReject("number too long")
            r |= (c & 15) << sh
            sh += 4
            if not c & 16:
                if sh > 4 and (c & 15) == 0:
                    raise BHEReject("number not in shortest form")
                return r
    except StopIteration:
        raise BHEReject("ran out of slots inside a number")


def _arg_raw(lo, hi, v):
    """spec mode: one argument as raw bytes in the envelope (size from its range)."""
    span = hi - lo if lo >= 0 else max(-lo, hi) * 2 + 1
    w = 1 if span < 256 else 2 if span < 65536 else 4
    u = v - lo if lo >= 0 else _zz(v)
    return u.to_bytes(w, "big"), w


# ------------------------------------------------------------------ encoder
def node(a, b=0, c=0):
    for x in (a, b, c):
        assert 0 <= x < 32
    return (a << 10) | (b << 5) | c


def _signed_args(cid):
    return [lo < 0 for (n, lo, hi) in BY_ID[cid][2]]


# re-encode with the signed flags (kept simple: signed args are always zigzagged)
def _encode_nums(slots, cid, nums, mode):
    for n, s in zip(nums, _signed_args(cid)):
        put_num(slots, _zz(n) if s else n, mode)


def encode(cmds, mode="leanc"):
    """cmds: [(cid, [values])] -> body bytes (whole 2-byte nodes). Framing (counter + check) is separate.
    mode "leanc" = the DEFAULT since Dec 15 (Shio's decision): no TILDE, 1-slot command count, v5 numbers.
    mode "stream" = the Nov 15 default (TILDE + BATCH + count), still available; "lean" = no count (weaker checks)."""
    if mode == "stream":
        return encode_stream(cmds, "v5")
    if mode == "lean":
        return encode_lean(cmds)
    if mode == "leanc":
        return encode_lean(cmds, counted=True)
    if not 1 <= len(cmds) <= 31:
        raise ValueError("1-31 commands per packet")
    nodes = []
    batch = len(cmds) > 1
    if batch:
        nodes.append(node(TILDE, BATCH, len(cmds)))
    for cid, vals in cmds:
        addr = BY_ID[cid][1]
        nums = norm(cid, vals)
        head = ([] if batch else [TILDE]) + list(addr)
        args = BY_ID[cid][2]
        if mode == "spec":
            exp = 0
            if len(args) == 1 and args[0][1] >= 0 and nums[0] <= 30 and len(head) < 3:
                exp = nums[0] + 1
            slots = head + ([exp] if len(head) < 3 else [])
            slots += [0] * (-len(slots) % 3)
            nodes += [node(*slots[i:i + 3]) for i in range(0, len(slots), 3)]
            if args and exp == 0:
                raw = b"".join(_arg_raw(lo, hi, v)[0] for (n, lo, hi), v in zip(args, vals))
                raw += b"\0" * (len(raw) % 2)
                nodes.append(node(TILDE, ENVELOPE, len(raw) // 2))
                nodes += [struct.unpack(">H", raw[i:i + 2])[0] for i in range(0, len(raw), 2)]
            continue
        slots = list(head)
        _encode_nums(slots, cid, nums, mode)
        slots += [0] * (-len(slots) % 3)
        nodes += [node(*slots[i:i + 3]) for i in range(0, len(slots), 3)]
    return b"".join(struct.pack(">H", n) for n in nodes)


# ------------------------------------------------------------------ strict decoder
def decode(body, mode="leanc"):
    """body bytes -> [(cid, [values])]. Anything not exactly as the grammar allows -> BHEReject."""
    if mode == "stream":
        return decode_stream(body, "v5")
    if mode == "lean":
        return decode_lean(body)
    if mode == "leanc":
        return decode_lean(body, counted=True)
    if len(body) == 0 or len(body) % 2:
        raise BHEReject("body must be whole nodes")
    nodes = [struct.unpack(">H", body[i:i + 2])[0] for i in range(0, len(body), 2)]
    raw_ok = set()                                              # envelope bytes are raw, not nodes

    class _SL(list):
        def __getitem__(self, i):
            if isinstance(i, int) and i not in raw_ok and nodes[i] >> 15:
                raise BHEReject("BUBBLE node in a command packet (C6)")
            return list.__getitem__(self, i)
    sl = _SL(((n >> 10) & 31, (n >> 5) & 31, n & 31) for n in nodes)
    pos = 0
    out = []
    a, b, c = sl[0]
    if a != TILDE:
        raise BHEReject("a command packet must start with TILDE")
    if b == BATCH:
        if not 2 <= c <= 31:
            raise BHEReject("batch count must be 2-31")
        count, batch, pos = c, True, 1
    else:
        count, batch = 1, False
    for _ in range(count):
        if pos >= len(sl):
            raise BHEReject("batch runs past the end of the packet")
        s = list(sl[pos])
        pos += 1
        if not batch:
            s = s[1:]                                           # drop the TILDE (already checked)
        elif s[0] == TILDE:
            raise BHEReject("TILDE-led stack inside a batch")
        if s[0] in (0, TILDE, ENVELOPE, BATCH):
            raise BHEReject(f"slot {s[0]} can't start a command")
        if s[0] == PAGE:
            if len(s) < 2 or (PAGE, s[1]) not in BY_ADDR:
                raise BHEReject("unknown entry on page 31")
            addr, rest = (PAGE, s[1]), s[2:]
        else:
            if (s[0],) not in BY_ADDR:
                raise BHEReject(f"unknown library entry {s[0]}")
            addr, rest = (s[0],), s[1:]
        cid = BY_ADDR[addr]
        args = BY_ID[cid][2]
        if mode == "spec":
            exp = rest[0] if rest else 0
            if any(rest[1:]):
                raise BHEReject("padding slot not empty")
            if exp:
                if not (len(args) == 1 and args[0][1] >= 0 and exp - 1 <= args[0][2] - args[0][1]):
                    raise BHEReject("exponent not allowed here")
                vals = [exp - 1 + args[0][1]]
            elif args:
                if pos >= len(sl) or sl[pos][:2] != (TILDE, ENVELOPE):
                    raise BHEReject("arguments missing (no envelope)")
                L = sl[pos][2]
                pos += 1
                if L == 0 or pos + L > len(sl):
                    raise BHEReject("envelope length runs past the packet")
                raw_ok.update(range(pos, pos + L))
                raw = b"".join(struct.pack(">H", n) for n in nodes[pos:pos + L])
                pos += L
                vals, k = [], 0
                for (n, lo, hi) in args:
                    w = _arg_raw(lo, hi, lo if lo >= 0 else 0)[1]
                    if k + w > len(raw):
                        raise BHEReject("envelope too short")
                    u = int.from_bytes(raw[k:k + w], "big")
                    k += w
                    v = u + lo if lo >= 0 else _unzz(u)
                    if not lo <= v <= hi:
                        raise BHEReject("argument out of range")
                    vals.append(v)
                if len(raw) - k > 1 or any(raw[k:]) or (len(raw) + 1) // 2 * 2 != len(raw) or L != (k + 1) // 2:
                    raise BHEReject("envelope length or padding wrong")
            else:
                vals = []
            out.append((cid, vals))
            continue
        # number-slot modes: this command's slots = its free slots + following data nodes as needed
        slots = list(rest)
        nums = []

        def gen():
            nonlocal pos
            i = 0
            while True:
                if i < len(slots):
                    yield slots[i]
                    i += 1
                elif pos < len(sl):
                    slots.extend(sl[pos])
                    pos += 1
                else:
                    return
        g = gen()
        for (n, lo, hi), sgn in zip(args, _signed_args(cid)):
            z = get_num(g, mode)
            v = _unzz(z) if sgn else z
            v = v + lo if lo >= 0 else v
            if not lo <= v <= hi:
                raise BHEReject("argument out of range")
            nums.append(v)
        # how many slots did we consume? everything after must be zero padding to the node edge
        consumed = _count_consumed(rest, args, nums, cid, mode)
        tail = slots[consumed:]
        if any(tail):
            raise BHEReject("padding slot not empty")
        out.append((cid, nums))
    if pos != len(sl):
        raise BHEReject("extra nodes after the last command")
    for i in range(len(nodes)):
        sl[i]                                                   # every non-envelope node must be a STACK
    return out


def _count_consumed(rest, args, vals, cid, mode):
    s = []
    _encode_nums(s, cid, norm(cid, vals), mode)
    return len(s)


# ------------------------------------------------------------------ design option: one continuous slot stream
def encode_stream(cmds, mode="v5"):
    """OPTION, not in v7: like the batch, but the commands' slots run on without padding each command to a
    node edge (the way BHO already packs telemetry). TILDE (+ BATCH n when n > 1) once, then
    entry / page entry / argument slots back to back, zero-padded only at the very end."""
    if not 1 <= len(cmds) <= 31:
        raise ValueError("1-31 commands per packet")
    slots = [TILDE] + ([BATCH, len(cmds)] if len(cmds) > 1 else [])
    for cid, vals in cmds:
        slots += list(BY_ID[cid][1])
        _encode_nums(slots, cid, norm(cid, vals), mode)
    slots += [0] * (-len(slots) % 3)
    return b"".join(struct.pack(">H", node(*slots[i:i + 3])) for i in range(0, len(slots), 3))


def decode_stream(body, mode="v5"):
    if len(body) == 0 or len(body) % 2:
        raise BHEReject("body must be whole nodes")
    nodes = [struct.unpack(">H", body[i:i + 2])[0] for i in range(0, len(body), 2)]
    if any(n >> 15 for n in nodes):
        raise BHEReject("BUBBLE node in a command packet")
    slots = [s for n in nodes for s in ((n >> 10) & 31, (n >> 5) & 31, n & 31)]
    it = iter(slots)
    used = [0]

    def nxt():
        used[0] += 1
        return next(it)

    class It:
        def __iter__(self):
            return self

        def __next__(self):
            return nxt()
    g = It()
    try:
        if nxt() != TILDE:
            raise BHEReject("must start with TILDE")
        first = nxt()
        if first == BATCH:
            count = nxt()
            if not 2 <= count <= 31:
                raise BHEReject("batch count must be 2-31")
            first = None
        else:
            count = 1
        out = []
        for _ in range(count):
            e = first if first is not None else nxt()
            first = None
            if e == PAGE:
                addr = (PAGE, nxt())
            else:
                addr = (e,)
            if addr not in BY_ADDR:
                raise BHEReject("unknown library entry")
            cid = BY_ADDR[addr]
            vals = []
            for (n, lo, hi), sgn in zip(BY_ID[cid][2], _signed_args(cid)):
                z = get_num(g, mode)
                v = _unzz(z) if sgn else z
                v = v + lo if lo >= 0 else v
                if not lo <= v <= hi:
                    raise BHEReject("argument out of range")
                vals.append(v)
            out.append((cid, vals))
    except StopIteration:
        raise BHEReject("ran out of slots")
    rest = slots[used[0]:]
    if any(rest) or len(rest) >= 3:
        raise BHEReject("padding wrong")
    return out


# ------------------------------------------------------------------ design option: LEAN (no TILDE, no count)
def encode_lean(cmds, counted=False):
    """OPTION (Dec 15, 2026): a command packet is just entry + argument slots, back to back (v5 numbers).
    No TILDE (the packet type already says 'commands'), no BATCH count (the library's argument counts tell
    the decoder where each command ends; a 0 slot where a command would start = the end, since entry 0
    does not exist). Zero-padded only at the very end. The frame (counter + CRC) gives the packet length."""
    if not cmds:
        raise ValueError("at least one command")
    if counted and not 1 <= len(cmds) <= 31:
        raise ValueError("1-31 commands per packet")
    slots = [len(cmds)] if counted else []     # counted: ONE slot = number of commands (1-31), no TILDE
    for cid, vals in cmds:
        slots += list(BY_ID[cid][1])
        _encode_nums(slots, cid, norm(cid, vals), "v5")
    slots += [0] * (-len(slots) % 3)
    return b"".join(struct.pack(">H", node(*slots[i:i + 3])) for i in range(0, len(slots), 3))


def decode_lean(body, counted=False):
    if len(body) == 0 or len(body) % 2:
        raise BHEReject("body must be whole nodes")
    nodes = [struct.unpack(">H", body[i:i + 2])[0] for i in range(0, len(body), 2)]
    if any(n >> 15 for n in nodes):
        raise BHEReject("BUBBLE node in a command packet")
    slots = [s for n in nodes for s in ((n >> 10) & 31, (n >> 5) & 31, n & 31)]
    pos = [0]

    class It:
        def __iter__(self):
            return self

        def __next__(self):
            if pos[0] >= len(slots):
                raise StopIteration
            pos[0] += 1
            return slots[pos[0] - 1]
    g = It()
    out = []
    want = None
    try:
        if counted:
            want = next(g)
            if want == 0:
                raise BHEReject("count must be 1-31")
        while pos[0] < len(slots) and (want is None and slots[pos[0]] != 0 or want is not None and len(out) < want):
            e = next(g)
            if e in (TILDE, ENVELOPE, BATCH):
                raise BHEReject("not a command entry")
            addr = (PAGE, next(g)) if e == PAGE else (e,)
            if addr not in BY_ADDR:
                raise BHEReject("unknown library entry")
            cid = BY_ADDR[addr]
            vals = []
            for (n, lo, hi), sgn in zip(BY_ID[cid][2], _signed_args(cid)):
                z = get_num(g, "v5")
                v = _unzz(z) if sgn else z
                v = v + lo if lo >= 0 else v
                if not lo <= v <= hi:
                    raise BHEReject("argument out of range")
                vals.append(v)
            out.append((cid, vals))
    except StopIteration:
        raise BHEReject("ran out of slots")
    rest = slots[pos[0]:]
    if not out or any(rest) or len(rest) >= 3 or (want is not None and len(out) != want):
        raise BHEReject("padding wrong")
    return out


# ------------------------------------------------------------------ framing (never-wrong rule, IV.8)
def crc16(b):
    import binascii
    return binascii.crc_hqx(bytes(b), 0xFFFF)


def frame(counter, body):
    """counter node + body + CRC-16 (the same wrapper is given to every format in the tests)."""
    p = struct.pack(">H", counter & 0xFFFF) + body
    return p + struct.pack(">H", crc16(p))


# ------------------------------------------------------------------ traffic (used by the tests)
def random_args(cid, rnd, counter=0, clock=0):
    name, _, args = BY_ID[cid]
    out = []
    for an, lo, hi in args:
        if an == "counter":
            v = (counter - rnd.randint(0, 40)) & 0xFFFF
        elif an == "percent" or an == "level" and hi == 100:
            v = rnd.choice([0, 100, 50, 25, 75] + [rnd.randrange(0, 101, 5)] * 3)
        elif an == "rpm":
            v = rnd.randrange(0, 6001, 100)
        elif an == "tenths_C":
            v = rnd.randint(180, 260)
        elif an == "time_s":
            v = clock + rnd.randint(1, 3600)
        elif an == "version":
            v = rnd.randint(256, 2000)
        elif an == "degrees":
            v = rnd.randint(-180, 180)
        elif an == "speed_mm_s":
            v = rnd.randrange(-500, 501, 10)
        elif an == "turn_mrad":
            v = rnd.randint(-300, 300)
        elif an == "offset":
            v = rnd.randint(-60, 60)
        elif an == "hz":
            v = rnd.choice([1, 2, 5, 10, 20, 50, 100])
        else:
            v = rnd.randint(lo, min(hi, lo + 11))
        out.append(v)
    return out


MIXES = {
    # weights per command (index = command number). "ops" = a mission-ops day (acks, heartbeats, valves...)
    "ops": [30, 14, 10, 9, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3, 3, 2, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    # switches only: small numbers (BH's 5-bit slots should do well)
    "switches": [0, 10, 8, 0, 12, 12, 10, 10, 0, 0, 6, 0, 10, 0, 0, 0, 5, 5, 0, 0, 4, 4, 4, 2, 0, 0, 3, 2, 0, 0],
    # big numbers: schedules, clocks, fan speeds, acks (bytes should do well)
    "bignum": [20, 0, 0, 5, 0, 0, 0, 0, 15, 5, 0, 5, 0, 5, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 15, 10, 0, 10, 0, 5],
}


def traffic(n_packets, mix="ops", seed=1):
    rnd = random.Random(seed)
    w = MIXES[mix]
    pk = []
    clock = 1_000_000
    for i in range(n_packets):
        k = rnd.choices([1, 2, 3, 4, 5, 6, 8], [55, 20, 10, 6, 4, 3, 2])[0]
        cmds = []
        for _ in range(k):
            cid = rnd.choices(range(len(LIBRARY)), w)[0]
            cmds.append((cid, random_args(cid, rnd, counter=i, clock=clock)))
        clock += rnd.randint(1, 30)
        pk.append(cmds)
    return pk


# ------------------------------------------------------------------ self-test
def selftest(verbose=True):
    res = []
    for mode in ("spec", "ue", "v5"):
        bad = 0
        n = 0
        for mix in MIXES:
            for cmds in traffic(3000, mix, seed=7):
                n += 1
                try:
                    if decode(encode(cmds, mode), mode) != cmds:
                        bad += 1
                except BHEReject:
                    bad += 1
        res.append((f"mode {mode}: {n:,} packets encode -> decode exactly", bad == 0, f"{bad} wrong"))
    # every edge value of every argument
    for mode in ("spec", "ue", "v5"):
        bad = 0
        for cid, (name, addr, args) in BY_ID.items():
            for pick in (0, 1):
                vals = [lo if pick == 0 else hi for (n, lo, hi) in args]
                for cmds in ([(cid, vals)], [(cid, vals), (1, [])]):
                    try:
                        bad += decode(encode(cmds, mode), mode) != cmds
                    except BHEReject:
                        bad += 1
        res.append((f"mode {mode}: smallest and biggest value of every argument", bad == 0, f"{bad} wrong"))
    bad = 0
    for mix in MIXES:
        for cmds in traffic(3000, mix, seed=8):
            try:
                bad += decode_stream(encode_stream(cmds)) != cmds
            except BHEReject:
                bad += 1
    res.append(("option 'continuous slot stream': 9,000 packets round trip", bad == 0, f"{bad} wrong"))
    bad = 0
    for mix in MIXES:
        for cmds in traffic(3000, mix, seed=9):
            try:
                bad += decode_lean(encode_lean(cmds)) != cmds
            except BHEReject:
                bad += 1
    res.append(("option 'lean' (no TILDE, no count): 9,000 packets round trip", bad == 0, f"{bad} wrong"))
    bad = 0
    for cid, (name, addr, args) in BY_ID.items():
        for pick in (0, 1):
            vals = [lo if pick == 0 else hi for (n, lo, hi) in args]
            for cmds in ([(cid, vals)], [(cid, vals), (1, [])]):
                try:
                    bad += decode_lean(encode_lean(cmds)) != cmds
                except BHEReject:
                    bad += 1
    res.append(("option 'lean': smallest and biggest value of every argument", bad == 0, f"{bad} wrong"))
    for name, body in {"empty": b"", "odd length": b"\x04", "BUBBLE node": struct.pack(">H", 0x8005),
                       "only padding": struct.pack(">H", 0), "unknown entry": struct.pack(">H", node(5, 0, 0)),
                       "TILDE as entry": struct.pack(">H", node(TILDE, 27, 0)),
                       "extra empty node": encode_lean([(1, [])]) + struct.pack(">H", 0),
                       "argument out of range": struct.pack(">HH", node(16, 3, 0), node(31, 22, 4))}.items():
        try:
            decode_lean(body)
            res.append((f"option 'lean' refuses: {name}", False, "ACCEPTED"))
        except BHEReject:
            pass
    # refusals (must raise)
    must_refuse = {
        "empty": b"",
        "odd length": b"\x04",
        "BUBBLE node": struct.pack(">H", 0x8000 | 5),
        "no TILDE": struct.pack(">H", node(16, 3, 0)),
        "unknown entry": struct.pack(">H", node(TILDE, 5, 0)),
        "batch count 1": struct.pack(">H", node(TILDE, BATCH, 1)) + encode([(1, [])])[0:0] + struct.pack(">H", node(27)),
        "batch past the end": struct.pack(">HH", node(TILDE, BATCH, 3), node(27)),
        "TILDE inside a batch": struct.pack(">HHH", node(TILDE, BATCH, 2), node(27), node(TILDE, 27)),
        "extra node at the end": encode([(1, [])]) + struct.pack(">H", node(27)),
        "argument out of range": struct.pack(">HH", node(TILDE, 16, 3), node(31, 22, 4)),  # percent = 101
        "padding not empty": struct.pack(">H", node(TILDE, 27, 9)),
    }
    bad = []
    for name, body in must_refuse.items():
        try:
            decode(body, "ue")
            bad.append(name)
        except BHEReject:
            pass
    res.append((f"{len(must_refuse)} broken packets refused", not bad, f"accepted: {bad}"))
    if verbose:
        for name, ok, info in res:
            print(f"  {'PASS' if ok else 'FAIL'}  {name}  ({info})")
    return all(ok for _, ok, _ in res)


if __name__ == "__main__":
    print("ALL PASSED" if selftest() else "SOME FAILED")
