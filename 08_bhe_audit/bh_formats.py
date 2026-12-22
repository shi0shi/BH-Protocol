#!/usr/bin/env python3
"""
bh_formats.py - the formats BH is compared against, made honestly (Nov 14, 2026).

  CBOR (RFC 8949) and MessagePack: small encoders written here, then CHECKED against the official
  test vectors (RFC 8949 Appendix A; the MessagePack spec's examples). If a vector fails, nothing runs.
  Protobuf: Google's own library (google.protobuf), messages built at run time; every encoded packet
  is parsed back by the library to make sure it round-trips.
  LEB128 varints + zigzag: the plain "bytes" way a careful engineer would pack small numbers.

Run: python3 bh_formats.py     (prints the vector checks)
"""
import json
import struct


# ------------------------------------------------------------------ CBOR (RFC 8949)
def _cbor_head(major, n):
    if n < 24:
        return bytes([major << 5 | n])
    if n < 0x100:
        return bytes([major << 5 | 24, n])
    if n < 0x10000:
        return bytes([major << 5 | 25]) + struct.pack(">H", n)
    if n < 0x100000000:
        return bytes([major << 5 | 26]) + struct.pack(">I", n)
    return bytes([major << 5 | 27]) + struct.pack(">Q", n)


def cbor(x):
    if x is True:
        return b"\xf5"
    if x is False:
        return b"\xf4"
    if x is None:
        return b"\xf6"
    if isinstance(x, int):
        return _cbor_head(0, x) if x >= 0 else _cbor_head(1, -1 - x)
    if isinstance(x, float):
        return b"\xfb" + struct.pack(">d", x)
    if isinstance(x, str):
        b = x.encode()
        return _cbor_head(3, len(b)) + b
    if isinstance(x, (bytes, bytearray)):
        return _cbor_head(2, len(x)) + bytes(x)
    if isinstance(x, (list, tuple)):
        return _cbor_head(4, len(x)) + b"".join(cbor(v) for v in x)
    if isinstance(x, dict):
        return _cbor_head(5, len(x)) + b"".join(cbor(k) + cbor(v) for k, v in x.items())
    raise TypeError(type(x))


CBOR_VECTORS = [  # RFC 8949 Appendix A (subset: everything these tests use)
    (0, "00"), (1, "01"), (10, "0a"), (23, "17"), (24, "1818"), (25, "1819"), (100, "1864"),
    (1000, "1903e8"), (1000000, "1a000f4240"), (1000000000000, "1b000000e8d4a51000"),
    (-1, "20"), (-10, "29"), (-100, "3863"), (-1000, "3903e7"), ("", "60"), ("a", "6161"),
    ("IETF", "6449455446"), ([], "80"), ([1, 2, 3], "83010203"), ([1, [2, 3], [4, 5]], "8301820203820405"),
    ({}, "a0"), ({1: 2, 3: 4}, "a201020304"), ({"a": 1, "b": [2, 3]}, "a26161016162820203"),
    (True, "f5"), (False, "f4"), (None, "f6"), (1.1, "fb3ff199999999999a"),
]


# ------------------------------------------------------------------ MessagePack
def msgpack(x):
    if x is None:
        return b"\xc0"
    if x is True:
        return b"\xc3"
    if x is False:
        return b"\xc2"
    if isinstance(x, int):
        if 0 <= x < 128:
            return bytes([x])
        if -32 <= x < 0:
            return struct.pack("b", x)
        if x >= 0:
            for code, fmt, lim in ((0xcc, ">B", 1 << 8), (0xcd, ">H", 1 << 16), (0xce, ">I", 1 << 32)):
                if x < lim:
                    return bytes([code]) + struct.pack(fmt, x)
            return b"\xcf" + struct.pack(">Q", x)
        for code, fmt, lim in ((0xd0, ">b", 1 << 7), (0xd1, ">h", 1 << 15), (0xd2, ">i", 1 << 31)):
            if x >= -lim:
                return bytes([code]) + struct.pack(fmt, x)
        return b"\xd3" + struct.pack(">q", x)
    if isinstance(x, str):
        b = x.encode()
        if len(b) < 32:
            return bytes([0xa0 | len(b)]) + b
        if len(b) < 256:
            return b"\xd9" + bytes([len(b)]) + b
        return b"\xda" + struct.pack(">H", len(b)) + b
    if isinstance(x, (list, tuple)):
        if len(x) < 16:
            h = bytes([0x90 | len(x)])
        else:
            h = b"\xdc" + struct.pack(">H", len(x))
        return h + b"".join(msgpack(v) for v in x)
    if isinstance(x, dict):
        h = bytes([0x80 | len(x)]) if len(x) < 16 else b"\xde" + struct.pack(">H", len(x))
        return h + b"".join(msgpack(k) + msgpack(v) for k, v in x.items())
    raise TypeError(type(x))


MSGPACK_VECTORS = [  # from the MessagePack spec's format table
    (0, "00"), (127, "7f"), (128, "cc80"), (255, "ccff"), (256, "cd0100"), (65536, "ce00010000"),
    (-1, "ff"), (-32, "e0"), (-33, "d0df"), (-128, "d080"), (-129, "d1ff7f"), ("a", "a161"),
    ([1, 2, 3], "93010203"), ({"a": 1}, "81a16101"), ([], "90"), (None, "c0"), (True, "c3"),
]


# ------------------------------------------------------------------ varints
def zz(v):
    return 2 * v if v >= 0 else -2 * v - 1


def leb128(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


# ------------------------------------------------------------------ Protobuf (Google's library)
_PB = {}


def protobuf_classes():
    """Builds, at run time, the same .proto any engineer would write:
         message Cmd    { uint32 id = 1; repeated uint64 arg = 2 [packed]; }
         message CmdPkt { repeated Cmd cmd = 1; }
         message Flat   { repeated uint64 v = 1 [packed]; }      (schema known to both sides)
    Signed values are zigzagged by the caller (what sint does), unsigned ones are not: Protobuf's best case.
    """
    if _PB:
        return _PB
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    F = descriptor_pb2.FieldDescriptorProto
    fdp = descriptor_pb2.FileDescriptorProto(name="bh_compare.proto", package="bhc", syntax="proto3")
    m = fdp.message_type.add(name="Cmd")
    m.field.add(name="id", number=1, type=F.TYPE_UINT32, label=F.LABEL_OPTIONAL)
    m.field.add(name="arg", number=2, type=F.TYPE_UINT64, label=F.LABEL_REPEATED)
    m = fdp.message_type.add(name="CmdPkt")
    m.field.add(name="cmd", number=1, type=F.TYPE_MESSAGE, type_name=".bhc.Cmd", label=F.LABEL_REPEATED)
    m = fdp.message_type.add(name="Flat")
    m.field.add(name="v", number=1, type=F.TYPE_UINT64, label=F.LABEL_REPEATED)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    for name in ("Cmd", "CmdPkt", "Flat"):
        _PB[name] = message_factory.GetMessageClass(pool.FindMessageTypeByName("bhc." + name))
    return _PB


def pb_cmdpkt(cmds):
    P = protobuf_classes()
    msg = P["CmdPkt"]()
    for cid, args in cmds:
        c = msg.cmd.add()
        c.id = cid
        c.arg.extend(args)
    b = msg.SerializeToString()
    back = P["CmdPkt"]()
    back.ParseFromString(b)
    assert [(c.id, list(c.arg)) for c in back.cmd] == [(c, list(a)) for c, a in cmds]
    return b


def pb_flat(vals):
    P = protobuf_classes()
    msg = P["Flat"]()
    msg.v.extend(vals)
    b = msg.SerializeToString()
    back = P["Flat"]()
    back.ParseFromString(b)
    assert list(back.v) == list(vals)
    return b


def json_bytes(x):
    return json.dumps(x, separators=(",", ":")).encode()


# ------------------------------------------------------------------ checks
def check_vectors(verbose=True):
    bad = []
    for x, h in CBOR_VECTORS:
        if cbor(x).hex() != h:
            bad.append(("CBOR", x, cbor(x).hex(), h))
    for x, h in MSGPACK_VECTORS:
        if msgpack(x).hex() != h:
            bad.append(("MessagePack", x, msgpack(x).hex(), h))
    # Protobuf's own documentation example: field 1 = 150 -> 08 96 01
    P = protobuf_classes()
    c = P["Cmd"]()
    c.id = 150
    if c.SerializeToString().hex() != "089601":
        bad.append(("Protobuf", 150, c.SerializeToString().hex(), "089601"))
    if leb128(300).hex() != "ac02":
        bad.append(("LEB128", 300, leb128(300).hex(), "ac02"))
    if verbose:
        print(f"  CBOR: {len(CBOR_VECTORS)} RFC 8949 vectors, MessagePack: {len(MSGPACK_VECTORS)} spec vectors, "
              f"Protobuf: Google's library + its doc example, LEB128: 300 -> ac 02")
        print("  ALL MATCH" if not bad else f"  MISMATCH: {bad}")
    return not bad


if __name__ == "__main__":
    assert check_vectors()
