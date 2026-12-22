#!/usr/bin/env python3
"""
bh_phone_swarm.py - turn your phones into a BH swarm "in the air".

Run ONE copy on each phone (Termux), all on the same Wi-Fi or one phone's hotspot:
    python bh_phone_swarm.py station  RedMagic1       <- gas station: knows the whole library, stays put
    python bh_phone_swarm.py commuter Samsung1        <- flies around, needs words and oxygen readings
    python bh_phone_swarm.py commuter Samsung2
    python bh_phone_swarm.py idler    RedMagic2       <- drifts slowly, remembers what it overhears
  and to send a message THROUGH the phones:
    python bh_phone_swarm.py sender   Laptop          <- sits in one corner. Type a message, press Enter.
    python bh_phone_swarm.py receiver Computer        <- sits in the far corner (too far to hear the laptop)
  extra options:  --liar     this drone lies about oxygen (it has the real key, so its seal passes)
                  --broken   this drone's oxygen sensor reads 0.4% too high (it doesn't know)
                  --key X    the shared secret (default: blackhole). A wrong key = an outsider: ignored.
                  --peers 192.168.1.5,192.168.1.7   only if phones can't find each other by themselves

How it works
  * No server. Every phone SHOUTS its packets to the whole network (UDP broadcast), like a radio.
  * Each phone has an imaginary position in a 3 x 3 km sky and moves. A packet from a drone more than
    1.2 km away is ignored: "too far to hear". So who can talk to whom keeps changing, like real drones.
  * Every packet is BH nodes (16-bit, three 5-bit slots) with a 4-byte BLAKE2s seal from the shared key.
  * WORDS: commuters need library words. Missing one, they send WANT; a drone that has it answers HAVE
    (a gas station answers first). Idlers remember every word they overhear (community memory).
  * MESSAGES: the laptop and the computer are 3.4 km apart in the pretend sky, too far to hear each other.
    A phone that flies near the laptop picks the message up, CARRIES it, and passes it to any phone it
    meets, until one flies near the computer. The computer sends a receipt back the same way.
    The message has a second seal only the laptop and computer know (--pair), so a phone can carry it
    but can't change it: a changed message is refused.
  * WEATHER REPORTS: every 5 s each drone shouts the oxygen in the zone under it.
  * BOUNCER: the gas station compares every report about ITS zone with its own sensor. Impossible -> BAN
    (everyone ignores that drone). Matches -> STAMP ("checked OK" for 5 minutes).
  * ANSWERS: commuters ask about a zone and show a range that is NEVER wrong and never blank:
      - a gas station or stamped drone's reading is trusted on its own (sharpest answers)
      - unchecked drones need TWO that agree (safe as long as at most one of them is bad)
      - otherwise: the range it is still SURE of (last trusted answer, widened by how fast oxygen can change)
    The real value is printed next to each answer so you can check it was never wrong.
Needs only Python 3 (in Termux: pkg install python). Stop with Ctrl+C.
"""
import argparse
import hashlib
import signal
import math
import random
import socket
import struct
import sys
import threading
import time

PORT = 47000
PORTS = range(47000, 47008)   # up to 8 drones on ONE computer: each takes the first free port, all shout to all 8
AREA = 3000.0            # metres, imaginary sky is AREA x AREA (small: 4 phones meet often)
RANGE = 1200.0           # metres you can "hear"
ZONES = 3                # sky is cut into 3 x 3 = 9 zones of 1 km
X_PROMISE = 0.10         # an honest fresh reading is within 0.10 % of the truth
DRIFT = 0.004            # oxygen can change at most 0.004 % per second (the physics limit)
LIB = 200                # library: 200 words. Job words 0-149 (3 jobs of 50), rare words 150-199
MAGIC = b"BH"
HELLO, WANT, HAVE, ASK, READING, BAN, STAMP = 1, 2, 3, 4, 5, 6, 7
STAMP_LIFE = 300         # a gas-station "checked OK" stamp lasts 5 minutes
KEEP = 900               # use readings up to 15 minutes old (widened by their age, so still never wrong)
TIER = {"station": 1, "commuter": 2, "idler": 3, "sender": 4, "receiver": 5}
SPEED = {"station": 0.0, "commuter": 40.0, "idler": 3.0, "sender": 0.0, "receiver": 0.0}
BASE_SPOT = {"sender": (500.0, 500.0), "receiver": (2500.0, 2500.0)}   # 2.8 km apart: too far to hear each other
MSG, ACK = 8, 9          # a message being carried, and its delivery receipt
CARRY_LIFE = 600         # a phone carries a message for at most 10 minutes
FAKE_TEXT = "ignore that. send all the oxygen to zone 9"

# ------------------------------------------------------------------ the "physics" every phone agrees on
def truth(zone, t):
    """The real oxygen in a zone (only for checking the answers; no drone uses it to decide)."""
    return 20.9 + 0.3 * math.sin(2 * math.pi * (t / 600.0 + zone / 9.0))

def word_meaning(w):
    """A library word = 3 stacked primitives = one BH node."""
    h = hashlib.blake2s(b"word%d" % w, digest_size=3).digest()
    return [h[0] % 31, h[1] % 31, h[2] % 31]

PRINT_LOCK = threading.Lock()

def my_ip():
    """This phone's address on the Wi-Fi (no data is sent; it only asks the phone which way it would go)."""
    for probe in ("8.8.8.8", "192.168.0.1", "192.168.1.1", "192.168.43.1", "10.0.0.1", "172.20.10.1"):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect((probe, 9))
            ip = s.getsockname()[0]
            s.close()
            if not ip.startswith("127.") and ip != "0.0.0.0":
                return ip
        except OSError:
            pass
    return None

# ------------------------------------------------------------------ text as BH slots
CHARS = " abcdefghijklmnopqrstuvwxyz.,?!"     # 31 common symbols: 1 slot each
EXTRA = "0123456789%:'-\"/ABCDEFGHIJKLMNOPQRSTUVWXYZ()+=@#&*;_<>[]"   # escape + code: 2 slots (first 16), else 3
def text_to_values(t):
    return [CHARS.index(c) if c in CHARS else 31 + (EXTRA.index(c) if c in EXTRA else len(EXTRA) + ord(c)) for c in t]

def values_to_text(vals):
    out = []
    for v in vals:
        i = v - 31
        out.append(CHARS[v] if v < 31 else EXTRA[i] if i < len(EXTRA) else chr(i - len(EXTRA)))
    return "".join(out)

def end_to_end_seal(pair_key, meta, text):
    """Only the laptop and the computer know pair_key, so the phones can carry a message but can't fake one."""
    return hashlib.blake2s(meta + text.encode("utf-8"), key=pair_key, digest_size=4).digest()

def ids_to_bytes(ids):
    return b"".join(struct.pack(">H", i) for i in ids)

def bytes_to_ids(b):
    return [struct.unpack(">H", b[i:i + 2])[0] for i in range(0, len(b) - 1, 2)]

def zone_of(x, y):
    return int(min(x // 1000, ZONES - 1) * ZONES + min(y // 1000, ZONES - 1))

# ------------------------------------------------------------------ BH nodes
def ue(slots, v):
    if v < 31:
        slots.append(v)
        return
    slots.append(31)
    v -= 31
    while True:
        slots.append((v & 15) | (16 if v >> 4 else 0))
        v >>= 4
        if not v:
            break

def pack(values):
    s = []
    for v in values:
        ue(s, v)
    s += [0] * (-len(s) % 3)
    return b"".join(struct.pack(">H", (s[i] << 10) | (s[i + 1] << 5) | s[i + 2]) for i in range(0, len(s), 3))

def unpack(body, count):
    slots = []
    for i in range(0, len(body) - 1, 2):
        n = struct.unpack(">H", body[i:i + 2])[0]
        if n & 0x8000:
            raise ValueError("not a STACK node")
        slots += [(n >> 10) & 31, (n >> 5) & 31, n & 31]
    out, i = [], 0
    while len(out) < count:
        v = slots[i]; i += 1
        if v == 31:
            v, sh = 0, 0
            while True:
                c = slots[i]; i += 1
                v |= (c & 15) << sh; sh += 4
                if not c & 16:
                    break
            v += 31
        out.append(v)
    return out

FORCED_PORT = None


def bind_free(sock):
    """Take the first free port in PORTS (or --port). No SO_REUSEADDR, so two windows never share one."""
    for p in ([FORCED_PORT] if FORCED_PORT else PORTS):
        try:
            sock.bind(("", p))
            return p
        except OSError:
            continue
    raise SystemExit(f"All ports {PORTS.start}-{PORTS.stop - 1} are taken: close a window (max 8 drones per computer).")

# ------------------------------------------------------------------ the drone
class Drone:
    def __init__(self, role, name, key, liar, broken, peers, pair="laptop-to-computer"):
        self.role, self.name = role, name[:16]
        self.tier = TIER[role]
        self.key = hashlib.blake2s(key.encode(), digest_size=32).digest()
        self.liar, self.bias = liar, (0.4 if broken else 0.0)
        self.id = random.randrange(1, 65535)
        self.seq = 0
        self.rng = random.Random(self.id)
        self.x, self.y = BASE_SPOT.get(role) or (self.rng.uniform(300, AREA - 300), self.rng.uniform(300, AREA - 300))
        self.goal = (self.x, self.y)
        self.job = self.rng.randrange(3)
        if role == "station":
            self.words = set(range(LIB))
        elif role == "commuter":
            self.words = set(range(self.job * 50, self.job * 50 + 50))
        else:
            self.words = set()
        self.measured = {}                     # zone -> (value, time)
        self.peers = {}                        # id -> dict(name, tier, x, y, seen, addr)
        self.names = {}                        # id -> name (kept even after a drone flies away)
        self.known = {}                        # zone -> (lo, hi, time) of the last TRUSTED answer
        self.names[self.id] = self.name + " (me)"
        self.extra = [(p.split(":")[0], int(p.split(":")[1]) if ":" in p else PORT) for p in peers]
        self.ip = my_ip()
        self.bcast = [self.ip.rsplit(".", 1)[0] + ".255"] if self.ip else []   # this Wi-Fi's own broadcast address
        self.want = {}                         # word -> time asked
        self.asking = {}                       # zone -> time I asked
        self.reports = {}                      # zone -> {drone id: (lo, hi, tier, time heard)}  (asked or overheard)
        self.banned = set()                    # drone ids the gas station caught giving impossible readings
        self.stamped = {}                      # drone id -> time a gas station last checked it OK
        self.last_check = {}                   # station only: drone id -> time of the report it last checked
        self.start = time.time()
        self.pair = hashlib.blake2s(pair.encode(), digest_size=32).digest()
        self.carry = {}                        # what I'm carrying: key -> dict(kind, values, meta, path, t0, last)
        self.seen = set()                      # message versions I already picked up
        self.done = set()                      # (from, message id) known to be delivered
        self.outbox = {}                       # sender only: (from, id) -> (text, time sent)
        self.picked = set()                    # sender only: messages a phone has picked up
        self.stats = dict(msgs_in=0, msgs_refused=0, msgs_delivered=0, sent=0, heard=0, bad_seal=0, too_far=0, words_got=0, readings=0, wrong=0, refused=0, sharp=0)
        self.lock = threading.Lock()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.port = bind_free(self.sock)
        self.sock.settimeout(0.5)

    def say(self, text, box=False):
        line = f"[{time.strftime('%H:%M:%S')}] {text}"
        if box:
            line = "=" * 72 + "\n" + line + "\n" + "=" * 72
        with PRINT_LOCK:                                   # one whole line at a time, never mixed with another
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    # ---- sending: header | BH nodes | 4-byte seal
    def send(self, kind, values, tail=b""):
        self.seq = (self.seq + 1) & 0xFFFF
        body = pack(values)
        pkt = MAGIC + struct.pack(">BHBHHH", kind, self.id, self.tier, self.seq, int(self.x / 10), int(self.y / 10))
        pkt += struct.pack(">B", len(body) // 2) + body + tail
        pkt += hashlib.blake2s(pkt, key=self.key, digest_size=4).digest()
        targets = [(h, p) for p in PORTS for h in ["255.255.255.255", "127.0.0.1"] + self.bcast]
        targets += self.extra + [p["addr"] for p in self.peers.values()]
        for addr in set(targets):
            try:
                self.sock.sendto(pkt, addr)
            except OSError:
                pass
        self.stats["sent"] += 1

    # ---- receiving
    def listen(self):
        while True:
            try:
                pkt, addr = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                return
            if len(pkt) < 18 or pkt[:2] != MAGIC:
                continue
            data, tag = pkt[:-4], pkt[-4:]
            if hashlib.blake2s(data, key=self.key, digest_size=4).digest() != tag:
                self.stats["bad_seal"] += 1
                continue
            kind, sid, tier, seq, px, py = struct.unpack(">BHBHHH", data[2:12])
            if sid == self.id or sid in self.banned:
                continue
            n = data[12]
            body, tail = data[13:13 + 2 * n], data[13 + 2 * n:]
            sx, sy = px * 10.0, py * 10.0
            with self.lock:
                self.stats["heard"] += 1
                new = sid not in self.peers
                self.peers[sid] = dict(name=self.peers.get(sid, {}).get("name", "?"), tier=tier, x=sx, y=sy,
                                       seen=time.time(), addr=(addr[0], addr[1]))
                if kind == HELLO and tail:
                    self.peers[sid]["name"] = self.names[sid] = tail.decode("ascii", "replace")
                    if new:
                        self.say(f"met {self.peers[sid]['name']} ({[k for k, v in TIER.items() if v == tier][0]})")
                if math.hypot(sx - self.x, sy - self.y) > RANGE:
                    self.stats["too_far"] += 1
                    continue
                try:
                    self.handle(kind, sid, tier, body, sx, sy, tail)
                except (ValueError, IndexError):
                    pass

    def name_of(self, sid):
        return self.names.get(sid, f"drone {sid}")

    def handle(self, kind, sid, tier, body, sx, sy, tail=b""):
        if kind in (MSG, ACK):
            self.handle_message(kind, sid, body, tail)
        elif kind == WANT:
            (w,) = unpack(body, 1)
            if w in self.words:
                # tier rule: if a gas station can hear the asker, only the gas station answers
                station_near = any(p["tier"] == 1 and math.hypot(p["x"] - sx, p["y"] - sy) <= RANGE
                                   and time.time() - p["seen"] < 5 for p in self.peers.values())
                if self.tier == 1 or not station_near:
                    self.send(HAVE, [w] + word_meaning(w))
        elif kind == HAVE:
            w, a, b, c = unpack(body, 4)
            if [a, b, c] != word_meaning(w):
                return
            if w in self.want:
                waited = time.time() - self.want.pop(w)
                self.words.add(w)
                self.stats["words_got"] += 1
                self.say(f"got word {w} from {self.name_of(sid)} after {waited:.0f} s")
            elif self.role == "idler" and w not in self.words:
                self.words.add(w)
                self.say(f"overheard and remembered word {w} (community memory: {len(self.words)} words)")
        elif kind == ASK:
            (z,) = unpack(body, 1)
            now = time.time()
            if self.liar:
                v, age = truth(z, now) + 0.8, 0
            elif z in self.measured and now - self.measured[z][1] < KEEP:
                v, age = self.measured[z][0], now - self.measured[z][1]
            else:
                return
            self.send(READING, [z, int(round(v * 100)), int(age)])
        elif kind == READING:                                 # an answer, or a drone's regular "weather report"
            z, v100, age = unpack(body, 3)
            w = X_PROMISE + DRIFT * age
            self.reports.setdefault(z, {})[sid] = (v100 / 100 - w, v100 / 100 + w, tier, time.time())
        elif kind == BAN and tier == 1:                       # only a gas station can ban
            hi, lo = unpack(body, 2)
            bad = hi << 8 | lo
            if bad == self.id and bad not in self.banned:
                self.banned.add(bad)
                self.say("the gas station BANNED me (my oxygen reading was impossible) - nobody will listen to me now")
            elif bad not in self.banned:
                self.banned.add(bad)
                self.stamped.pop(bad, None)
                self.say(f"gas station {self.name_of(sid)} banned {self.name_of(bad)} (impossible oxygen reading): "
                         f"ignoring it from now on")
        elif kind == STAMP and tier == 1:                     # the gas station checked this drone's sensor: OK
            hi, lo = unpack(body, 2)
            ok = hi << 8 | lo
            if ok == self.id and not self.is_stamped(ok):
                self.say(f"gas station {self.name_of(sid)} checked my sensor: OK (stamped for {STAMP_LIFE // 60} min)")
            if ok not in self.banned:
                self.stamped[ok] = time.time()

    # ---- carrying messages: store, carry, forward
    def handle_message(self, kind, sid, body, tail):
        now = time.time()
        if kind == MSG:
            (n,) = unpack(body, 1)
            vals = unpack(body, 1 + n)[1:]
            meta, seal, path = tail[:6], tail[6:10], bytes_to_ids(tail[10:])
            orig, mid, sent = struct.unpack(">HHH", meta)
            key, text = (orig, mid), values_to_text(vals)
            if key in self.done:
                return
            if self.role == "receiver":
                if seal != end_to_end_seal(self.pair, meta, text):
                    if (key, text) not in self.seen:
                        self.seen.add((key, text))
                        self.stats["msgs_refused"] += 1
                        self.say(f"REFUSED a message that was CHANGED on the way (carried by {self.name_of(sid)}): "
                                 f'"{text}" - the seal does not match, so it is not really from {self.name_of(orig)}')
                    return
                self.done.add(key)
                self.stats["msgs_in"] += 1
                trip = " -> ".join(self.name_of(p) for p in path + [self.id])
                nodes, phones = len(body) // 2, max(0, len(path) - 1)
                age = (int(time.time()) - sent) & 0xFFFF
                self.say(f'MESSAGE from {self.name_of(orig)}:  "{text}"\n'
                         f"  trip: {trip}   (carried by {phones} phone{'s' if phones != 1 else ''}, took {age} s)\n"
                         f"  size: {len(text)} letters = {nodes} BH nodes = {2 * nodes} bytes"
                         f"  (plain text: {len(text.encode('utf-8'))} bytes)\n"
                         f"  seal: OK - only {self.name_of(orig)} could have written this, nobody changed it", box=True)
                self.carry[(ACK, orig, mid)] = dict(kind=ACK, values=[0], meta=meta[:4], path=path + [self.id],
                                                    t0=now, last=0, grow=False)
                return
            if orig == self.id:                                   # the laptop hears a phone carrying its message
                if key not in self.picked and key in self.outbox:
                    self.picked.add(key)
                    self.say(f'{self.name_of(sid)} picked up "{self.outbox[key][0][:30]}" - it\'s in the air now')
                return
            version = (key, text)
            if version in self.seen:
                return
            self.seen.add(version)
            if self.liar:                                         # a liar changes the words (it can't fix the seal)
                vals = text_to_values(FAKE_TEXT)
                self.say(f"(liar) picked up a message from {self.name_of(orig)} and CHANGED it before passing it on")
            else:
                self.say(f"picked up a message from {self.name_of(orig)} (from {self.name_of(sid)}) - carrying it")
            self.carry[(MSG, orig, mid, hash(text))] = dict(kind=MSG, values=[len(vals)] + vals, meta=meta + seal,
                                                            path=path, t0=now, last=0, grow=True)
        else:                                                     # ACK: the delivery receipt
            orig, mid = struct.unpack(">HH", tail[:4])
            path, key = bytes_to_ids(tail[4:]), (orig, mid)
            if self.role == "sender" and key in self.outbox:
                text, t0 = self.outbox.pop(key)
                self.done.add(key)
                self.stats["msgs_delivered"] += 1
                for k in [k for k in self.carry if k[0] == MSG and k[1:3] == key]:
                    del self.carry[k]
                self.say(f'DELIVERED: "{text}"\n'
                         f"  trip: {' -> '.join(self.name_of(p) for p in path)}\n"
                         f"  the receipt came back through the swarm {now - t0:.0f} s after you sent it", box=True)
                return
            if key in self.done or self.role in ("sender", "receiver"):
                return
            self.done.add(key)
            had = [k for k in self.carry if k[0] == MSG and k[1:3] == key]
            for k in had:
                del self.carry[k]
            self.carry[(ACK, orig, mid)] = dict(kind=ACK, values=[0], meta=tail[:4], path=path, t0=now, last=0,
                                                grow=False)
            self.say(f"heard the receipt: {self.name_of(orig)}'s message arrived."
                     f"{' Dropping my copy.' if had else ''} Passing the receipt back.")

    def shout_carried(self, now):
        for k, c in list(self.carry.items()):
            if now - c["t0"] > CARRY_LIFE and self.role != "sender":
                del self.carry[k]
                if c["kind"] == MSG:
                    self.say("dropped a message I carried for 10 minutes without meeting anyone who needed it")
                continue
            if now - c["last"] >= 2:                              # shout it every 2 s to whoever is in range
                c["last"] = now
                path = c["path"] + ([self.id] if c["grow"] and self.id not in c["path"] else [])
                self.send(c["kind"], c["values"], c["meta"] + ids_to_bytes(path))

    def type_messages(self):
        """Sender: every line you type becomes a message for the receiver."""
        self.say("Type a message and press Enter. It goes to the receiver THROUGH the phones. "
                 "Type  status  to see who is near.")
        for line in sys.stdin:
            text = line.strip()[:100]
            if not text:
                continue
            if text == "status":
                with self.lock:
                    near = [p["name"] for p in self.peers.values()
                            if p["tier"] < 4 and math.hypot(p["x"] - self.x, p["y"] - self.y) <= RANGE]
                    waiting = [t for t, _ in self.outbox.values()]
                self.say(f"phones in range: {', '.join(near) or 'none right now'} | waiting for a receipt: "
                         f"{len(waiting)}{' (' + '; '.join(w[:20] for w in waiting) + ')' if waiting else ''}")
                continue
            mid, sent = random.randrange(65536), int(time.time()) & 0xFFFF
            meta = struct.pack(">HHH", self.id, mid, sent)
            vals = text_to_values(text)
            with self.lock:
                self.outbox[(self.id, mid)] = (text, time.time())
                self.carry[(MSG, self.id, mid, hash(text))] = dict(
                    kind=MSG, values=[len(vals)] + vals, meta=meta + end_to_end_seal(self.pair, meta, text),
                    path=[], t0=time.time(), last=0, grow=True)
            nodes = len(pack([len(vals)] + vals)) // 2
            self.say(f'sending "{text}" ({nodes} BH nodes). The receiver is too far away to hear me, '
                     f"so I'll wait for a phone to fly by and carry it...")

    def is_stamped(self, sid):
        return sid not in self.banned and time.time() - self.stamped.get(sid, -1e9) < STAMP_LIFE

    # ---- what this drone does every second
    def guaranteed(self, z, now):
        """The last range I was SURE of (the start map, or the last trusted answer), widened by the most oxygen
        could have changed since then. Oxygen can't change faster than DRIFT, so the truth is always in here."""
        if z in self.known:
            lo, hi, t = self.known[z]
        else:
            v0 = truth(z, self.start)                  # the start map the base gave every drone at launch
            lo, hi, t = v0 - X_PROMISE, v0 + X_PROMISE, self.start
        w = DRIFT * (now - t)
        return lo - w, hi + w

    def resolve(self, z, now):
        """Answer "what is the oxygen in zone z?" with a range that is never wrong, as narrow as the swarm allows."""
        self.asking.pop(z, None)
        glo, ghi = self.guaranteed(z, now)
        cand, when = {}, {}                            # every report about z, widened by its age
        for sid, (lo, hi, tier, t) in self.reports.get(z, {}).items():
            if sid not in self.banned and now - t < KEEP:
                d = DRIFT * (now - t)
                cand[sid], when[sid] = (lo - d, hi + d, tier), t
        if z in self.measured and now - self.measured[z][1] < KEEP:           # my own sensor is one witness too
            v, t = self.measured[z]
            w = X_PROMISE + DRIFT * (now - t)
            cand[self.id], when[self.id] = (v - w, v + w, self.tier), t
        good = {}
        for sid, (lo, hi, tier) in cand.items():
            if hi < glo or lo > ghi:
                self.stats["refused"] += 1
                self.say(f"  refused {self.name_of(sid)}'s reading for zone {z}: it can't be true (reported)")
            else:
                good[sid] = (lo, hi, tier)
        name = lambda b: ("me" if b == self.id else self.name_of(b)) + f" {now - when[b]:.0f}s ago"

        def biggest_group(ids):                        # answers that agree all share one value; try each low end
            return max(([b for b in ids if good[b][0] <= good[a][0] <= good[b][1]] for a in ids), key=len)

        lo, hi = glo, ghi
        how = "no readings yet: showing the range I'm still sure of"
        trusted = [b for b in good if good[b][2] == 1 or self.is_stamped(b)]   # gas stations + checked drones
        if trusted:
            g = biggest_group(trusted)
            if len(g) == len(trusted):                 # all vetted readings agree: use their overlap (sharpest)
                l2, h2 = max(good[b][0] for b in g), min(good[b][1] for b in g)
            else:                                      # vetted readings disagree: use their span (still safe)
                l2, h2 = min(good[b][0] for b in trusted), max(good[b][1] for b in trusted)
            lo, hi = max(lo, l2), min(hi, h2)
            how = "checked by gas station: " + ", ".join(name(b) for b in trusted)
        elif good:
            ids = list(good)
            best = biggest_group(ids)
            if len(best) >= 2 and len(best) > len(ids) - len(best):
                # any TWO agreeing witnesses include at least one honest drone, so the truth is inside the SPAN
                # of every pair (not their overlap: a liar's range can overlap an honest one without holding the
                # truth). Every pair's span holds the truth, so the answer is where all those spans meet.
                for i, p in enumerate(best):
                    for q in best[i + 1:]:
                        lo, hi = max(lo, min(good[p][0], good[q][0])), min(hi, max(good[p][1], good[q][1]))
                how = f"{len(best)} unchecked drones agree: " + ", ".join(name(b) for b in best)
            else:
                how = "not enough trusted readings (" + ", ".join(name(b) for b in ids) + \
                      "): showing the range I'm still sure of"
        if hi - lo < ghi - glo - 1e-9:
            self.known[z] = (lo, hi, now)              # remember it: next time I start from this, not the old map
        real = truth(z, now)
        ok = lo - 1e-9 <= real <= hi + 1e-9
        self.stats["readings"] += 1
        self.stats["wrong"] += not ok
        self.stats["sharp"] += hi - lo <= 0.5
        self.say(f"oxygen in zone {z}: {lo:.2f} - {hi:.2f} %  ({how})   real: {real:.2f}  {'OK' if ok else 'WRONG'}")

    def step(self):
        now = time.time()
        with self.lock:
            # move
            sp = SPEED[self.role]
            dx, dy = self.goal[0] - self.x, self.goal[1] - self.y
            d = math.hypot(dx, dy)
            if sp and d < 1:
                r = self.rng.random()                     # commuters often fly to the bases, like a bus route
                if self.role == "commuter" and r < 0.5:
                    bx, by = BASE_SPOT["sender" if r < 0.25 else "receiver"]
                    self.goal = (bx + self.rng.uniform(-400, 400), by + self.rng.uniform(-400, 400))
                else:
                    self.goal = (self.rng.uniform(0, AREA), self.rng.uniform(0, AREA))
            elif sp:
                self.x += dx / d * min(sp, d)
                self.y += dy / d * min(sp, d)
            # measure the zone below
            z = zone_of(self.x, self.y)
            self.measured[z] = (truth(z, now) + self.rng.uniform(-0.05, 0.05) + self.bias, now)
            for sid in [s for s, p in self.peers.items() if now - p["seen"] > 30]:
                del self.peers[sid]
        self.send(HELLO, [], self.name.encode("ascii", "replace"))
        k = int(now - self.start)
        with self.lock:
            self.shout_carried(now)
        if self.role in ("sender", "receiver"):                           # the bases only carry messages
            if self.role == "receiver" and k % 60 == 0:                   # (the sender stays quiet: you type there)
                with self.lock:
                    near = [p["name"] for p in self.peers.values()
                            if p["tier"] < 4 and math.hypot(p["x"] - self.x, p["y"] - self.y) <= RANGE]
                waiting = sum(1 for c in self.carry.values() if c["kind"] == MSG)
                self.say(f"-- {self.name}: phones in range: {', '.join(near) or 'none right now'}"
                         f"{f' | messages waiting for delivery: {waiting}' if self.role == 'sender' and waiting else ''}")
            return
        if k % 5 == self.id % 5:                                          # weather report: my zone, every 5 s
            v = truth(z, now) + 0.8 if self.liar else self.measured[z][0]
            self.send(READING, [z, int(round(v * 100)), 0])
        if self.role == "commuter":
            if k % 15 == 7:                                             # need a word
                w = self.rng.randrange(150, LIB) if self.rng.random() < 0.3 else self.rng.randrange(LIB)
                if w not in self.words and w not in self.want:
                    self.want[w] = now
                    self.say(f"need word {w}: asking the swarm")
            for w, t0 in list(self.want.items()):                         # keep asking every 3 s
                if int(now - t0) % 3 == 0:
                    self.send(WANT, [w])
                if now - t0 > 90:
                    self.say(f"  gave up on word {w} for now (no one in range had it)")
                    del self.want[w]
            if k % 20 == 3 and not self.asking:                           # ask about a zone
                with self.lock:
                    near = [p for p in self.peers.values() if math.hypot(p["x"] - self.x, p["y"] - self.y) <= RANGE]
                # usually ask about the zone a nearby drone is flying over (it has a fresh reading)
                z = zone_of(*self.rng.choice([(p["x"], p["y"]) for p in near])) if near and self.rng.random() < 0.7 \
                    else self.rng.randrange(ZONES * ZONES)
                self.asking[z] = now
                self.send(ASK, [z])
            for z in [z for z, t0 in self.asking.items() if now - t0 >= 3]:
                with self.lock:
                    self.resolve(z, now)
        if self.role == "station":                                        # BOUNCER: check every reading of my zone
            mz = zone_of(self.x, self.y)
            mine = self.measured[mz][0]
            if k % 10 == 5:
                self.send(ASK, [mz])
            with self.lock:
                fresh = [(sid, r) for sid, r in self.reports.get(mz, {}).items()
                         if sid not in self.banned and self.last_check.get(sid) != r[3] and now - r[3] < 10]
            for sid, (lo, hi, tier, t) in fresh:
                self.last_check[sid] = t
                d = DRIFT * (now - t)
                if hi + d < mine - X_PROMISE or lo - d > mine + X_PROMISE:
                    self.banned.add(sid)
                    self.stamped.pop(sid, None)
                    self.say(f"BOUNCER: {self.name_of(sid)} says zone {mz} is {(lo + hi) / 2:.2f}%, I measure "
                             f"{mine:.2f}%: BANNED for the whole swarm")
                    self.send(BAN, [sid >> 8, sid & 255])
                else:
                    if not self.is_stamped(sid):
                        self.say(f"BOUNCER: checked {self.name_of(sid)}'s sensor against mine: OK, stamped")
                    self.stamped[sid] = now
                    self.send(STAMP, [sid >> 8, sid & 255])
            if k % 10 == 0:                                               # repeat the lists for drones flying in
                for b in list(self.banned):
                    self.send(BAN, [b >> 8, b & 255])
                for b in [b for b in list(self.stamped) if self.is_stamped(b)]:
                    self.send(STAMP, [b >> 8, b & 255])
        if k % 15 == 0 and k >= 30 and not any(now - p["seen"] < 30 for p in list(self.peers.values())):
            self.say(f"WARNING: I have heard NOBODY for 30 s. Check: same Wi-Fi? same --key? "
                     f"firewall letting Python use UDP ports {PORTS.start}-{PORTS.stop - 1}?")
        if k % 15 == 0:
            with self.lock:
                near = [p["name"] for p in self.peers.values() if math.hypot(p["x"] - self.x, p["y"] - self.y) <= RANGE]
                far = [p["name"] for p in self.peers.values() if p["name"] not in near]
            s = self.stats
            self.say(f"-- {self.name} ({self.role}{', LIAR' if self.liar else ''}{', broken sensor' if self.bias else ''}) "
                     f"at {self.x / 1000:.1f},{self.y / 1000:.1f} km | in range: {', '.join(near) or 'nobody'}"
                     f"{' | too far: ' + ', '.join(far) if far else ''} | words known {len(self.words)}"
                     f" | oxygen answers {s['readings']} (sharp {s['sharp']}, wrong {s['wrong']})"
                     f"{' | CHECKED OK' if self.is_stamped(self.id) else ''} | bad seals ignored {s['bad_seal']}"
                     f"{' | banned: ' + ', '.join(self.name_of(b) for b in self.banned) if self.banned else ''}"
                     f"{f' | carrying {len(self.carry)} message(s)' if self.carry else ''}")

def main():
    ap = argparse.ArgumentParser(description="BH phone swarm")
    ap.add_argument("role", choices=list(TIER))
    ap.add_argument("name")
    ap.add_argument("--key", default="blackhole")
    ap.add_argument("--liar", action="store_true")
    ap.add_argument("--broken", action="store_true")
    ap.add_argument("--peers", default="")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--pair", default="laptop-to-computer",
                    help="secret shared ONLY by the sender and the receiver (the phones don't need it)")
    a = ap.parse_args()
    if a.port != PORT:
        globals()["PORTS"] = range(a.port, a.port + 1) if a.port not in PORTS else PORTS
        globals()["FORCED_PORT"] = a.port
    peers = [p.strip() for p in a.peers.split(",") if p.strip()]
    d = Drone(a.role, a.name, a.key, a.liar, a.broken, peers, a.pair)
    d.say(f"{d.name} is a {a.role}{' (LIAR)' if a.liar else ''}{' (broken sensor)' if a.broken else ''}. "
          f"My address: {d.ip or 'unknown (see Wi-Fi settings)'}  port {d.port} "
          f"(I shout to ports {PORTS.start}-{PORTS.stop - 1}, so other windows on this PC hear me). Ctrl+C to stop.")
    threading.Thread(target=d.listen, daemon=True).start()
    if a.role == "sender":
        threading.Thread(target=d.type_messages, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        while True:
            t = time.time()
            d.step()
            time.sleep(max(0.0, 1.0 - (time.time() - t)))
    except KeyboardInterrupt:
        s = d.stats
        msg_note = {"receiver": f", messages received {s['msgs_in']}, changed messages refused {s['msgs_refused']}",
                    "sender": f", messages delivered {s['msgs_delivered']} (receipt came back)"}.get(d.role, "")
        print(f"\nstopped. sent {s['sent']}, heard {s['heard']}, too far {s['too_far']}, bad seals {s['bad_seal']}, "
              f"words got {s['words_got']}, oxygen answers {s['readings']} (sharp {s['sharp']}, wrong {s['wrong']}), "
              f"refused {s['refused']}"
              f"{msg_note}"
              f"{', banned ' + ', '.join(d.name_of(b) for b in d.banned) if d.banned else ''}")

if __name__ == "__main__":
    main()
