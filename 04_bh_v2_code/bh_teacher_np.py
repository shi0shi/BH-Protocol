"""bh_teacher_np.py - the BH "teacher": a small learned clean-up filter, with EXACT integer math.

What it does: takes the base picture (wavelet, H.264, ...) and guesses what the original looked like (removes blur,
ringing and blockiness). Trained on the RTX 3090 with bh_teacher_train.py (PyTorch), or on any CPU with this file.

Why integer: the encoder and the decoder must get the very same pixels, or the promise fix-up layer would patch the
wrong values. Every weight is a whole number (-127..127), every activation a whole number (0..255), every sum stays
below 2^24, and rounding is done with shifts. So numpy, PyTorch on a GPU and the JavaScript viewer all agree exactly.
The promise layer still checks every pixel afterwards: the teacher can make the picture better, but it can never
make a pixel more than X wrong ("the AI can't lie by more than X").

Model file (.bhm), all numbers big-endian, every chunk with a CRC-32 (same belt as .bhi):
  signature 89 42 48 4D 0D 0A 1A 0A ("\\x89BHM\\r\\n\\x1a\\n")
  HEAD  version u8 (1), planes u8 (image planes in and out: 3 = RGB, 1 = one plane), qchan u8 (1 = extra quality
        input), nlayers u8, kind u8 (0 = still pictures / wavelet base, 1 = video / H.264 base, 2 = video / AV1 base)
  LAYR  (one per layer) cin u16, cout u16, relu u8, shift u8, weights int8 [cout][3][3][cin], bias int32 [cout]
  INFO  text: what it was trained on, when, scores
  END
The model's ID is the SHA-256 of the whole file; a .bhi/.bhv that used a teacher stores that ID (a declared library
link: if the decoder doesn't have the exact same model, it refuses instead of showing a wrong picture).
"""
import hashlib
import struct
import zlib

import numpy as np

SIG = b"\x89BHM\r\n\x1a\n"
IN_SHIFT = 6          # input real value = (pixel - 128) / 64  ->  integer input = pixel - 128
OUT_SHIFT = 6         # output real value * 64 = correction in pixels
MAX_ACC = 1 << 24     # every sum must stay below this, so float32 GPUs are exact too


# ----------------------------------------------------------------------------- file format
def _chunk(kind, data):
    t = kind.encode("ascii")
    return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)


def save_bhm(path, layers, planes, qchan, kind, info):
    """layers: list of dict(W=int8 array [cout,3,3,cin], b=int32 [cout], shift=int, relu=bool)."""
    out = SIG + _chunk("HEAD", struct.pack(">BBBBB", 1, planes, qchan, len(layers), kind))
    for L in layers:
        W = np.asarray(L["W"], np.int8); cout, _, _, cin = W.shape
        out += _chunk("LAYR", struct.pack(">HHBB", cin, cout, int(L["relu"]), int(L["shift"])) + W.tobytes() +
                      np.asarray(L["b"], ">i4").tobytes())
    out += _chunk("INFO", info.encode("utf-8")) + _chunk("END ", b"")
    with open(path, "wb") as f:
        f.write(out)
    return hashlib.sha256(out).hexdigest()


def load_bhm(path_or_bytes):
    blob = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, "rb").read()
    if blob[:8] != SIG:
        raise ValueError("not a BH model file")
    pos, layers, head, info = 8, [], None, ""
    while pos < len(blob):
        n, = struct.unpack(">I", blob[pos:pos + 4]); kind = blob[pos + 4:pos + 8].decode("ascii", "replace")
        data = blob[pos + 8:pos + 8 + n]
        crc, = struct.unpack(">I", blob[pos + 8 + n:pos + 12 + n])
        if len(data) != n or zlib.crc32(blob[pos + 4:pos + 8 + n]) & 0xFFFFFFFF != crc:
            raise ValueError("model file damaged: refusing it")
        pos += 12 + n
        if kind == "HEAD":
            head = struct.unpack(">BBBBB", data)
        elif kind == "LAYR":
            cin, cout, relu, shift = struct.unpack(">HHBB", data[:6])
            nw = cout * 9 * cin
            W = np.frombuffer(data[6:6 + nw], np.int8).reshape(cout, 3, 3, cin)
            b = np.frombuffer(data[6 + nw:6 + nw + 4 * cout], ">i4").astype(np.int64)
            layers.append(dict(W=W, b=b, relu=bool(relu), shift=shift))
        elif kind == "INFO":
            info = data.decode("utf-8", "replace")
        elif kind == "END ":
            break
    if head is None or len(layers) != head[3]:
        raise ValueError("model file incomplete")
    return IntNet(layers, planes=head[1], qchan=head[2], kind=head[4], info=info,
                  model_id=hashlib.sha256(blob[:pos]).hexdigest())


# ----------------------------------------------------------------------------- exact integer inference
def _im2col(a):
    """a: (H, W, C) -> (H*W, 9*C), edge-replicated border, column order (ky, kx, c)."""
    H, W, C = a.shape
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    cols = np.empty((H, W, 9, C), a.dtype)
    for ky in range(3):
        for kx in range(3):
            cols[:, :, ky * 3 + kx, :] = p[ky:ky + H, kx:kx + W, :]
    return cols.reshape(H * W, 9 * C)


class IntNet:
    def __init__(self, layers, planes, qchan, kind=0, info="", model_id=""):
        self.layers, self.planes, self.qchan, self.kind, self.info, self.model_id = layers, planes, qchan, kind, info, model_id
        for L in layers:
            cout, _, _, cin = L["W"].shape
            bound = 9 * cin * 127 * 255 + int(np.abs(L["b"]).max(initial=0))
            if bound >= MAX_ACC:
                raise ValueError("layer too wide for exact float32 maths (keep 9*cin*127*255 below 2^24)")

    def _run(self, x):
        """x: (H, W, cin) int (centred input). Returns integer correction (H, W, planes)."""
        a = x.astype(np.float64)
        H, W = x.shape[:2]
        for L in self.layers:
            Wm = L["W"].reshape(L["W"].shape[0], -1).T.astype(np.float64)       # (9*cin, cout)
            acc = _im2col(a) @ Wm + L["b"].astype(np.float64)                   # exact: whole numbers < 2^24
            sh = L["shift"]
            v = np.floor((acc + (1 << (sh - 1))) / (1 << sh)) if sh > 0 else acc
            a = (np.clip(v, 0, 255) if L["relu"] else np.clip(v, -255, 255)).reshape(H, W, -1)
        return a.astype(np.int32)

    def apply(self, img, qv=0, band=64):
        """img: uint8 (H, W) or (H, W, planes). qv: quality value 0-255 (how coarse the base was). Returns uint8."""
        squeeze = img.ndim == 2
        im = img[..., None] if squeeze else img
        H, W, C = im.shape
        if C != self.planes:
            raise ValueError(f"model expects {self.planes} planes, got {C}")
        x = im.astype(np.int32) - 128
        if self.qchan:
            x = np.concatenate([x, np.full((H, W, 1), int(qv) - 128, np.int32)], 2)
        n = len(self.layers); out = np.zeros((H, W, C), np.int32)
        for y0 in range(0, H, band):                 # in bands, with n rows of overlap: same result as one piece
            y1 = min(H, y0 + band); a0 = max(0, y0 - n); a1 = min(H, y1 + n)
            out[y0:y1] = self._run(x[a0:a1])[y0 - a0:y0 - a0 + (y1 - y0)]
        res = np.clip(im.astype(np.int32) + out, 0, 255).astype(np.uint8)
        return res[..., 0] if squeeze else res


# ----------------------------------------------------------------------------- small CPU trainer (float), then export
class FloatNet:
    """Same shape as the GPU trainer's net: conv3x3 + ReLU layers, last layer gives the correction."""

    def __init__(self, cin, planes, width=16, depth=3, seed=0):
        rng = np.random.default_rng(seed)
        dims = [cin] + [width] * (depth - 1) + [planes]
        self.W, self.b = [], []
        for i in range(depth):
            fan = 9 * dims[i]
            W = rng.normal(0, np.sqrt(2.0 / fan), (fan, dims[i + 1])).astype(np.float32)
            if i == depth - 1:
                W *= 0.0          # start as "change nothing": it can only learn real corrections
            self.W.append(W); self.b.append(np.zeros(dims[i + 1], np.float32))
        self.m = [np.zeros_like(p) for p in self.W + self.b]; self.v = [np.zeros_like(p) for p in self.W + self.b]; self.t = 0

    @staticmethod
    def _cols(a):
        N, H, W, C = a.shape
        p = np.pad(a, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        cols = np.empty((N, H, W, 9, C), a.dtype)
        for ky in range(3):
            for kx in range(3):
                cols[:, :, :, ky * 3 + kx, :] = p[:, ky:ky + H, kx:kx + W, :]
        return cols.reshape(N * H * W, 9 * C)

    @staticmethod
    def _uncols(g, shape):
        """adjoint of _cols (edge padding: border gradients fold back onto the edge pixels)."""
        N, H, W, C = shape
        g = g.reshape(N, H, W, 9, C)
        p = np.zeros((N, H + 2, W + 2, C), g.dtype)
        for ky in range(3):
            for kx in range(3):
                p[:, ky:ky + H, kx:kx + W, :] += g[:, :, :, ky * 3 + kx, :]
        p[:, 1, :, :] += p[:, 0, :, :]; p[:, H, :, :] += p[:, H + 1, :, :]
        p[:, :, 1, :] += p[:, :, 0, :]; p[:, :, W, :] += p[:, :, W + 1, :]
        return p[:, 1:H + 1, 1:W + 1, :]

    def forward(self, x, keep=False):
        acts, a = [], x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            cols = self._cols(a); z = cols @ W + b
            N, H, Wd, _ = a.shape
            last = i == len(self.W) - 1
            o = z if last else np.maximum(z, 0)
            if keep:
                acts.append((a.shape, cols, z))
            a = o.reshape(N, H, Wd, -1)
        return (a, acts) if keep else a

    def step(self, x, target, lr=1e-3):
        out, acts = self.forward(x, keep=True)
        diff = out - target; loss = float(np.mean(diff ** 2))
        g = (2.0 / diff.size) * diff.reshape(-1, diff.shape[-1])
        grads_W, grads_b = [None] * len(self.W), [None] * len(self.W)
        for i in range(len(self.W) - 1, -1, -1):
            shape, cols, z = acts[i]
            if i != len(self.W) - 1:
                g = g * (z > 0)
            grads_W[i] = cols.T @ g; grads_b[i] = g.sum(0)
            if i:
                g = self._uncols(g @ self.W[i].T, shape).reshape(-1, shape[-1])
        self.t += 1
        params = self.W + self.b; grads = grads_W + grads_b
        for j, (p, gr) in enumerate(zip(params, grads)):
            self.m[j] = 0.9 * self.m[j] + 0.1 * gr; self.v[j] = 0.999 * self.v[j] + 0.001 * gr * gr
            mh = self.m[j] / (1 - 0.9 ** self.t); vh = self.v[j] / (1 - 0.999 ** self.t)
            p -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(p.dtype)
        return loss

    def to_int(self, calib_x):
        """Power-of-two scales: weights int8, activations 0-255. calib_x: some real inputs to measure ranges."""
        _, acts = self.forward(calib_x, keep=True)
        fa = [IN_SHIFT]
        for i in range(len(self.W) - 1):
            z = np.maximum(acts[i][2], 0)
            hi = max(float(np.percentile(z, 99.99)), 1e-3)
            fa.append(int(np.floor(np.log2(255.0 / hi))))
        fa.append(OUT_SHIFT)
        layers = []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            cin = W.shape[0] // 9; cout = W.shape[1]
            fw = int(np.floor(np.log2(127.0 / max(float(np.abs(W).max()), 1e-6))))
            fw = min(fw, 14)
            sh = fw + fa[i] - fa[i + 1]
            while sh < 1:
                fw += 1; sh += 1
            Wq = np.clip(np.round(W * 2.0 ** fw), -127, 127).astype(np.int8)
            bq = np.round(b * 2.0 ** (fw + fa[i])).astype(np.int64)
            layers.append(dict(W=Wq.T.reshape(cout, 3, 3, cin), b=bq, shift=sh, relu=i < len(self.W) - 1))
        return layers
