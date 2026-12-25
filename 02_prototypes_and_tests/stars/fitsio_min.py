"""Minimal FITS reader (2-D primary image), so no extra libraries are needed."""
import numpy as np

def read_fits(path):
    raw = open(path, "rb").read()
    hdr, pos = {}, 0
    while True:
        block = raw[pos:pos + 2880]
        pos += 2880
        end = False
        for i in range(0, 2880, 80):
            card = block[i:i + 80].decode("ascii", "replace")
            key = card[:8].strip()
            if key == "END":
                end = True
                break
            if card[8:10] == "= ":
                hdr[key] = card[10:].split("/")[0].strip().strip("'").strip()
        if end:
            break
    bp, n1, n2 = int(hdr["BITPIX"]), int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
    dt = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}[bp]
    data = np.frombuffer(raw[pos:pos + n1 * n2 * abs(bp) // 8], dt).reshape(n2, n1).astype(np.float64)
    data = data * float(hdr.get("BSCALE", 1)) + float(hdr.get("BZERO", 0))
    return hdr, data
