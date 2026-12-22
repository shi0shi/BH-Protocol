"""
BH Receiver
===========
Listens for an incoming BH-encoded message, decodes it back to words,
and reports real measured transfer time and byte count.

PROTOCOL (simple, length-prefixed):
  1. Sender sends 2 bytes (big-endian uint16) = number of nodes to follow.
  2. Sender sends that many 2-byte nodes (big-endian), back to back.
  3. Receiver sends back a 1-byte ACK (0x01) once fully received.

NOTE ON BYTE ORDER: this uses big-endian ("network byte order") on
purpose -- that's the standard convention for cross-machine protocols so
both sides agree on how to read a multi-byte value, which is the actual
answer to the "how do we guarantee left-to-right reading" question from
earlier in the spec discussion.

USAGE:
  python bh_receiver.py [port]
  (defaults to port 5050 if not given; listens on all interfaces)
"""

import socket
import struct
import sys
import time

from gravity_rule_v2 import unpack_node

# Same toy vocabulary as the benchmark, reversed for decoding display.
TOY_LEXICON = {
    "system": 5, "alert": 12, "status": 9, "critical": 3,
    "temperature": 7, "sensor": 21, "value": 2, "ok": 4,
    "warning": 8, "error": 11,
}
REVERSE_LEXICON = {v: k for k, v in TOY_LEXICON.items()}


def decode_packets(raw_packets):
    words = []
    for raw in raw_packets:
        node = unpack_node(raw)
        if node.kind == "STACK":
            for pid in node.primitive_ids:
                words.append(REVERSE_LEXICON.get(pid, f"<unknown id {pid}>"))
        else:
            words.append(f"<bubble link to {node.origin}>")
    return words


def run_receiver(port: int):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", port))
    server.listen(1)
    print(f"Listening on port {port}... waiting for sender.")

    conn, addr = server.accept()
    print(f"Connection from {addr}")

    t_start = time.perf_counter()

    # Step 1: read the 2-byte node count header
    header = conn.recv(2)
    (node_count,) = struct.unpack(">H", header)

    # Step 2: read that many 2-byte nodes
    expected_bytes = node_count * 2
    data = b""
    while len(data) < expected_bytes:
        chunk = conn.recv(expected_bytes - len(data))
        if not chunk:
            break
        data += chunk

    t_end = time.perf_counter()

    raw_packets = [struct.unpack(">H", data[i:i + 2])[0] for i in range(0, len(data), 2)]

    t_decode_start = time.perf_counter()
    words = decode_packets(raw_packets)
    t_decode_end = time.perf_counter()

    # Step 3: ACK back to sender
    conn.sendall(b"\x01")

    print("\n=== Received ===")
    print(f"Nodes: {node_count}  Bytes: {len(data)}")
    print(f"Decoded: {' '.join(words)}")
    print(f"\nNetwork transfer time (real, measured): {(t_end - t_start) * 1000:.3f} ms")
    print(f"Local decode time (real, measured):      {(t_decode_end - t_decode_start) * 1e6:.3f} microseconds")

    conn.close()
    server.close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5050
    run_receiver(port)
