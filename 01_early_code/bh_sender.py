"""
BH Sender
=========
Encodes a text message into BH v2 packets and sends it to a receiver
over a real socket connection, timing encode, send, and round-trip.

USAGE:
  python bh_sender.py <host> <port> "text to send"
  Example: python bh_sender.py 127.0.0.1 5050 "system alert critical"

For a first test, run the receiver and sender on the SAME machine using
host = 127.0.0.1 (localhost) before trying two separate networks --
that isolates whether the encode/decode logic works correctly from
whatever real networking setup (port forwarding, public IP, etc.) you
still need to handle for the two-networks version.
"""

import socket
import struct
import sys
import time

from gravity_rule_v2 import pack_stack_node

TOY_LEXICON = {
    "system": 5, "alert": 12, "status": 9, "critical": 3,
    "temperature": 7, "sensor": 21, "value": 2, "ok": 4,
    "warning": 8, "error": 11,
}


def encode_text(text: str):
    """One word per node (conservative/safe mode) -- see benchmark v2 for
    why cross-word packing is deliberately NOT done here yet."""
    packets = []
    for word in text.lower().replace(",", "").replace(".", "").split():
        pid = TOY_LEXICON.get(word, 1)  # unknown words fall back to id 1 for this baseline
        packets.append(pack_stack_node([pid]))
    return packets


def run_sender(host: str, port: int, text: str):
    t_encode_start = time.perf_counter()
    packets = encode_text(text)
    t_encode_end = time.perf_counter()

    payload = b"".join(struct.pack(">H", p) for p in packets)
    header = struct.pack(">H", len(packets))

    print(f'Encoding: "{text}"')
    print(f"Encoded to {len(packets)} nodes = {len(payload)} bytes")
    print(f"UTF-8 would be: {len(text.encode('utf-8'))} bytes")
    print(f"Encode time (real, measured): {(t_encode_end - t_encode_start) * 1e6:.3f} microseconds")

    t_connect_start = time.perf_counter()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((host, port))
    t_connect_end = time.perf_counter()

    t_send_start = time.perf_counter()
    sock.sendall(header + payload)
    ack = sock.recv(1)  # wait for receiver's ack
    t_send_end = time.perf_counter()

    print(f"\nConnect time: {(t_connect_end - t_connect_start) * 1000:.3f} ms")
    print(f"Send + round-trip ack time (real, measured): {(t_send_end - t_send_start) * 1000:.3f} ms")
    ack_ok = (ack == b'\x01')
    print(f"ACK received: {ack_ok}")

    sock.close()


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print('Usage: python bh_sender.py <host> <port> "text to send"')
        sys.exit(1)
    host = sys.argv[1]
    port = int(sys.argv[2])
    text = sys.argv[3]
    run_sender(host, port, text)
