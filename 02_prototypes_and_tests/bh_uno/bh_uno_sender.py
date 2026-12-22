#!/usr/bin/env python3
"""
bh_uno_sender.py - the PC side of the BH Uno demo.

Sends moon-base oxygen readings to the Arduino as BH packets (4 a second), keyframe every 10.
Answers the Uno's 'K' (keyframe please) right away, and prints the sound level the Uno sends back.

Type a command and press Enter:
  leak        start / stop an oxygen leak (drops 0.1% a second, down to 18.5%)
  drop 5      lose the next 5 seconds of packets (like a bad radio): the display shows a range
  cut         stop sending until you type 'ok'
  ok          resume sending
  bad         send one damaged packet (a flipped bit): the CRC catches it
  fake        an ATTACKER sends a fake "21.0%" packet with a correct CRC. Watch: the CRC can't stop
              it, the Uno believes it. That's why BH needs the BHK seal (next step).
  status      show how many packets the Uno has heard (OK / damaged)
  quit        stop (the display then shows a range that widens every second: it no longer knows)

Needs: Python 3 and pyserial  (pip install pyserial)
Run:   python bh_uno_sender.py               (it lists your ports and asks which one)
       python bh_uno_sender.py COM3          (Windows; use the port the Arduino IDE shows)
       python bh_uno_sender.py /dev/ttyUSB0  (Linux)
Test without a board:  python bh_uno_sender.py --selftest   (writes test_stream.bin + test_expect.txt)
"""
VERSION = "v3 (checks the link by itself)"
import binascii
import math
import random
import struct
import sys
import threading
import time

SYNC_DOWN, SYNC_UP = 0xB7, 0xB8
PREDICT = [0, 1]                         # channel 0 oxygen: hold; channel 1 tick counter: linear

class Slots:
    def __init__(self):
        self.s = []

    def ue(self, v):
        if v < 31:
            self.s.append(v)
            return
        self.s.append(31)
        v -= 31
        while True:
            self.s.append((v & 15) | (16 if v >> 4 else 0))
            v >>= 4
            if not v:
                break

    def nodes(self):
        s = self.s + [0] * (-len(self.s) % 3)
        return b"".join(struct.pack(">H", (s[i] << 10) | (s[i + 1] << 5) | s[i + 2]) for i in range(0, len(s), 3))

zz = lambda v: 2 * v if v >= 0 else -2 * v - 1

class Sender:
    """mode "v2" (Nov 15): empty packets when nothing changed + dense or sparse, whichever is smaller.
    mode "v1": the Oct sender (sparse only, never empty), kept for comparisons."""
    def __init__(self, mode="v2"):
        self.seq, self.last, self.prev, self.mode = 0, None, None, mode

    def predict(self, c):
        return 2 * self.last[c] - self.prev[c] if PREDICT[c] else self.last[c]

    def packet(self, vals, key):
        dense = False
        if key or self.last is None:
            key = True
            s = Slots()
            for v in vals:
                s.ue(zz(v))
            self.prev = list(vals)
        else:
            res = [v - self.predict(c) for c, v in enumerate(vals)]
            s = Slots()
            idx = 0
            for c, r in enumerate(res):
                if r:
                    s.ue(c - idx)
                    s.ue(zz(r))
                    idx = c + 1
            s.ue(len(vals) - idx)
            if self.mode == "v2":
                if not any(res):
                    s = Slots()                                  # empty: "nothing changed"
                else:
                    d = Slots()
                    for r in res:
                        d.ue(zz(r))
                    if (len(d.s) + 2) // 3 < (len(s.s) + 2) // 3:
                        s, dense = d, True
            self.prev = list(self.last)
        self.last = list(vals)
        body = s.nodes()
        head = bytes([(0x80 if key else 0) | self.seq, (0x80 if dense else 0) | len(body) // 2])
        self.seq = (self.seq + 1) & 127
        pkt = head + body
        return bytes([SYNC_DOWN]) + pkt + struct.pack(">H", binascii.crc_hqx(pkt, 0xFFFF))

class Oxygen:
    def __init__(self):
        self.v, self.leak, self.t = 209.0, False, 0

    def step(self, dt):
        self.t += dt
        if self.leak:
            self.v = max(185.0, self.v - 1.0 * dt)             # 0.1 % per second
        else:
            self.v = min(209.0, self.v + 0.5 * dt)
        return int(round(self.v + 1.5 * math.sin(self.t / 6)))

def fake_packet(seq, tick):
    s = Slots()
    s.ue(zz(210)); s.ue(zz(tick))
    body = s.nodes()
    pkt = bytes([0x80 | seq, len(body) // 2]) + body
    return bytes([SYNC_DOWN]) + pkt + struct.pack(">H", binascii.crc_hqx(pkt, 0xFFFF))

REPORT = {"vals": None}

def read_up(port, ask_event, stop):
    """Read what the Uno sends: 'K' = keyframe please; 0xB8 frames = sound level."""
    buf = bytearray()
    while not stop.is_set():
        b = port.read(1)
        if not b:
            continue
        x = b[0]
        if not buf:
            if x == ord("K"):
                ask_event.set()
            elif x == SYNC_UP:
                buf.append(x)
            continue
        buf.append(x)
        if len(buf) >= 3 and len(buf) == 3 + 2 * buf[2] + 2:
            pkt = bytes(buf[1:-2])
            if struct.unpack(">H", bytes(buf[-2:]))[0] == binascii.crc_hqx(pkt, 0xFFFF):
                slots = []
                for i in range(buf[2]):
                    n = (buf[3 + 2 * i] << 8) | buf[4 + 2 * i]
                    slots += [(n >> 10) & 31, (n >> 5) & 31, n & 31]
                vals, i = [], 0
                while i < len(slots) and len(vals) < 3:
                    v = slots[i]; i += 1
                    if v == 31:
                        v, sh = 0, 0
                        while i < len(slots):
                            c = slots[i]; v |= (c & 15) << sh; sh += 4; i += 1
                            if not c & 16:
                                break
                        v += 31
                    vals.append(v // 2 if v % 2 == 0 else -(v + 1) // 2)
                REPORT["vals"] = vals                          # shown only when you type: status
            buf.clear()
        elif len(buf) > 40:
            buf.clear()

def find_report(port, seconds):
    """Listen for the Uno's twice-a-second report (a real BH frame with a good CRC). True = the Uno is talking."""
    buf, end = bytearray(), time.time() + seconds
    while time.time() < end:
        buf += port.read(64)
        k = buf.find(bytes([SYNC_UP]))
        while k >= 0 and len(buf) >= k + 3:
            n = buf[k + 2]
            L = 3 + 2 * n + 2
            if n <= 8 and len(buf) >= k + L:
                pkt = bytes(buf[k + 1:k + L - 2])
                if struct.unpack(">H", bytes(buf[k + L - 2:k + L]))[0] == binascii.crc_hqx(pkt, 0xFFFF):
                    return True
            elif n <= 8:
                break
            k = buf.find(bytes([SYNC_UP]), k + 1)
    return False


def open_uno(portname):
    import serial
    for baud in (38400, 115200):
        print(f"  opening {portname} at {baud}...", flush=True)
        port = serial.Serial(portname, baud, timeout=0.05)
        time.sleep(2.0)                                            # the Uno restarts when the port opens
        if find_report(port, 2.5):
            print(f"  the Uno is talking at {baud}." + (" (That is the OLD sketch: it works, but upload the new "
                  "bh_uno.ino from the zip when you can.)" if baud != 38400 else ""), flush=True)
            return port
        port.close()
    print("  !! The Uno is NOT answering. Check, in this order:\n"
          "     1. Is this the right port? (Arduino IDE > Tools > Port shows it)\n"
          "     2. Is the Arduino IDE's Serial Monitor (or another sender) still open? Close it.\n"
          "     3. Upload bh_uno.ino from the zip again (Ctrl+U), then run this again.\n"
          "  Sending anyway at 38400 so you can see what happens.", flush=True)
    return serial.Serial(portname, 38400, timeout=0.05)


def main_serial(portname):
    print(f"BH Uno sender {VERSION}", flush=True)
    port = open_uno(portname)
    snd, oxy = Sender(), Oxygen()
    ask, stop = threading.Event(), threading.Event()
    state = dict(drop_until=0.0, cut=False, bad=False, fake=False)
    threading.Thread(target=read_up, args=(port, ask, stop), daemon=True).start()

    def commands():
        print(__doc__.split("Type a command")[1].split("Needs:")[0])
        for line in sys.stdin:
            w = line.strip().split()
            if not w:
                continue
            if w[0] == "leak":
                oxy.leak = not oxy.leak
                print("leak", "ON" if oxy.leak else "OFF")
            elif w[0] == "drop":
                state["drop_until"] = time.time() + (float(w[1]) if len(w) > 1 else 5)
                print("dropping packets...")
            elif w[0] == "cut":
                state["cut"] = True; print("link cut")
            elif w[0] == "ok":
                state["cut"] = False; state["drop_until"] = 0; print("link back")
            elif w[0] == "bad":
                state["bad"] = True
            elif w[0] == "fake":
                state["fake"] = True
            elif w[0] == "status":
                v = REPORT["vals"]
                sent_n = state.get("sent", [0])[0]
                if v and len(v) >= 3:
                    print(f"sent {sent_n} packets | Uno says: heard OK {v[1]}, damaged {v[2]} (sound pin {v[0]})")
                else:
                    print(f"sent {sent_n} packets | no report from the Uno yet (it is not answering)")
            elif w[0] == "quit":
                stop.set(); return
            else:
                print("commands: leak, drop 5, cut, ok, bad, fake, status, quit")
    threading.Thread(target=commands, daemon=True).start()

    tick, next_t = 0, time.time()
    sent = [0]
    check_at = time.time() + 3.0

    def link_check():
        v = REPORT["vals"]
        if v and len(v) >= 3 and v[1] > 0:
            print(f"\n  link check: the Uno heard {v[1]} packets OK. The display should show about 20 9 now.", flush=True)
        else:
            print("\n  !! link check: the Uno has heard 0 packets. See the checklist above (port / Serial Monitor / "
                  "upload the sketch again).", flush=True)
    state["sent"] = sent
    while not stop.is_set():
        if check_at and time.time() > check_at:
            check_at = 0
            link_check()
        if ask.wait(timeout=max(0.0, next_t - time.time())):   # the Uno asked: send a keyframe now
            ask.clear()
            if not state["cut"] and time.time() >= state["drop_until"]:
                port.write(snd.packet([int(round(oxy.v)), tick], key=True))
            continue
        next_t += 0.25
        tick += 1
        o2 = oxy.step(0.25)
        pkt = snd.packet([o2, tick], key=(tick % 10 == 0))
        if state["fake"]:
            state["fake"] = False
            port.write(fake_packet((snd.seq) & 127, tick))
            print("\nattacker sent a fake 21.0% with a correct CRC")
            continue
        if state["cut"] or time.time() < state["drop_until"]:
            continue
        if state["bad"]:
            state["bad"] = False
            b = bytearray(pkt); b[3] ^= 0x10; pkt = bytes(b)
            print("\nsent one damaged packet")
        port.write(pkt)
        sent[0] += 1
    port.close()

def selftest():
    """Scripted stream for test_mini.c: normal, a gap, damage, then a keyframe; plus the expected values."""
    rng = random.Random(1)
    snd = Sender()
    stream, expect = bytearray(), []
    o2 = 209
    for tick in range(1, 201):
        o2 = max(150, min(230, o2 + rng.choice([-1, 0, 0, 0, 1])))
        pkt = snd.packet([o2, tick], key=(tick % 10 == 0 or tick == 1))
        if 50 <= tick < 55:
            continue                                            # lost: Uno must ignore deltas until the keyframe at 60
        if tick == 120:
            b = bytearray(pkt); b[4] ^= 0x01; stream += b       # damaged: CRC must catch it
            continue
        stream += pkt
        trusted = not (50 <= tick < 60) and not (120 <= tick < 130)
        expect.append(f"{tick} {o2} {'ACCEPT' if trusted else 'REJECT'}")
    open("test_stream.bin", "wb").write(stream)
    open("test_expect.txt", "w").write("\n".join(expect) + "\n")
    print(f"wrote test_stream.bin ({len(stream)} bytes, {len(expect)} packets) and test_expect.txt")

def ask_port():
    try:
        from serial.tools import list_ports
        ports = [p.device for p in list_ports.comports()]
    except Exception:
        ports = []
    if ports:
        print("Ports on this PC: " + ", ".join(ports))
    name = input(f"Which port is the Uno on? [{ports[0] if ports else 'COM3'}]: ").strip()
    return name or (ports[0] if ports else "COM3")


if __name__ == "__main__":
    try:
        if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
            selftest()
        else:
            main_serial(sys.argv[1] if len(sys.argv) >= 2 else ask_port())
    except ImportError:
        print("\n!! pyserial is missing for THIS Python. Type:  python -m pip install pyserial")
        input("Press Enter to close.")
    except Exception as e:
        print(f"\n!! Stopped because of an error: {type(e).__name__}: {e}")
        if "PermissionError" in repr(e) or "Access is denied" in str(e) or "could not open" in str(e):
            print("   Another program is using the port. Close the Arduino IDE Serial Monitor / other senders.")
        input("Press Enter to close.")
