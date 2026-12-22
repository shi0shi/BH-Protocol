#!/usr/bin/env python3
"""
bha_hq_test.py - what happens to BHA when we UP THE QUALITY?

Two ladders, both scored on the 24 s voice memo (8 kHz):
  1. BHA (the voice MODEL: pitch + volume + hiss + tone pointer), sent more often:
        BHA-800 (every other 20 ms frame), BHA-1600 (every 20 ms), BHA-3200 (every 10 ms)
  2. BHA-W (WAVE mode, new): sends the actual sound wave. Each sample is guessed from the samples
     before it (the guess filter is learned from what the receiver already heard, so it costs nothing),
     and only the miss is sent, in steps of 2X+1, so NO sample is ever more than X away from the
     original (the promise rule, for sound). Common misses get short codes (the adaptive "Morse" coder).
Compared with Opus (the best everyday voice codec) at the same bitrates.
Scores: MCD (tone closeness, lower = better), SNR (wave closeness, higher = better), worst sample error.
Run: python3 bha_hq_test.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, "/home/claude")
import bha
from bhg_v3_photo import Coder, Model

OUT = "out_hq"


def align(ref, y):
    """Line y up with ref, including fractions of a sample (Opus is decoded at 48 kHz and resampled)."""
    n = min(len(ref), len(y))
    a, b = ref[:n], y[:n]
    N = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(a, N) * np.conj(np.fft.rfft(b, N)), N)
    c = np.r_[c[-400:], c[:401]]
    k = int(np.argmax(c))
    y0, y1, y2 = c[k - 1], c[k], c[k + 1]
    d = (k - 400) + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    f = np.fft.rfftfreq(N)
    return np.fft.irfft(np.fft.rfft(b, N) * np.exp(2j * np.pi * f * d), N)[:n]


def snr_worst(ref, y):
    ys = align(ref, y)
    a, e = ref[400:len(ys) - 400], (ref[:len(ys)] - ys)[400:-400]
    return 10 * np.log10((a @ a) / (e @ e + 1e-12)), int(np.abs(e).max() * 32767)


def snr(ref, y):
    """Wave closeness in dB after lining up (Opus adds a small delay)."""
    n = min(len(ref), len(y)) - 800
    best = -99.0
    for lag in range(-400, 401, 1):
        a = ref[400:400 + n - 400]
        b = y[400 + lag:400 + lag + n - 400]
        if len(b) < len(a):
            continue
        e = a - b
        best = max(best, 10 * np.log10((a @ a) / (e @ e + 1e-12)))
    return best


# ---------------------------------------------------------------------------- BHA-W (wave mode)
ORDER_W, BLOCK, HIST = 16, 32, 256


def wave_codec(coder, n, X, x=None):
    """x: int16-scale samples (encoder) or None (decoder). Returns the rebuilt samples."""
    enc = x is not None
    step = 2 * X + 1
    out = np.zeros(n, np.int64)
    models = {}
    win = np.hanning(2 * HIST)[HIST:]                         # recent samples count more
    a = np.zeros(ORDER_W + 1); a[0] = 1.0
    prev_mag = 0
    for i in range(n):
        if i % BLOCK == 0 and i >= 64:                        # re-learn the guess filter from what was heard
            h = out[max(0, i - HIST):i].astype(float)
            h = h * win[-len(h):]
            r = np.correlate(h, h, "full")[len(h) - 1:len(h) + ORDER_W]
            if r[0] > 1e-3:
                r[0] *= 1.0001
                a = bha.levinson(r, ORDER_W) * 0.998 ** np.arange(ORDER_W + 1)
        lo = max(0, i - ORDER_W)
        hist = out[lo:i][::-1].astype(float)
        pred = int(np.rint(-(a[1:1 + len(hist)] @ hist))) if len(hist) else 0
        ctx = min(prev_mag, 7)
        m = models.setdefault(ctx, Model(64))
        if enc:
            q = int(np.rint((int(x[i]) - pred) / step))
            z = 2 * q if q >= 0 else -2 * q - 1
            s = coder.symbol(m, min(z, 63))
            if s == 63:
                coder.uniform(1 << 18, z - 63)
        else:
            s = coder.symbol(m)
            z = s if s < 63 else 63 + coder.uniform(1 << 18)
            q = z // 2 if z % 2 == 0 else -(z + 1) // 2
        out[i] = int(np.clip(pred + q * step, -32768, 32767))
        prev_mag = 0 if q == 0 else int(np.log2(abs(q))) + 1
    return out


def bha_w(x, X):
    xi = np.clip(np.rint(x * 32767), -32768, 32767).astype(np.int64)
    c = Coder()
    y = wave_codec(c, len(xi), X, xi)
    stream = c.finish()
    back = wave_codec(Coder(np.unpackbits(np.frombuffer(stream, np.uint8))), len(xi), X)
    assert np.array_equal(back, y), "wave decoder disagrees"
    assert np.abs(y - xi).max() <= X
    return stream, y / 32767.0, int(np.abs(y - xi).max())


# ---------------------------------------------------------------------------- Opus
def opus(x, kbps, app="voip"):
    with tempfile.TemporaryDirectory() as t:
        bha.write_wav(f"{t}/in.wav", x)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", f"{t}/in.wav", "-c:a", "libopus", "-b:a", f"{kbps}k",
                        "-application", app, f"{t}/o.opus"], check=True)
        size = os.path.getsize(f"{t}/o.opus")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", f"{t}/o.opus", "-ar", "8000", "-ac", "1", f"{t}/o.wav"],
                       check=True)
        return size, bha.read_wav(f"{t}/o.wav")


def main():
    os.makedirs(OUT, exist_ok=True)
    x = bha.read_wav("memo8k.wav")
    secs = len(x) / bha.FS
    cb1, cb2 = bha.learn_library()
    rows = []
    # ladder 1: the voice model, more often
    for hop, every, label in ((160, 2, "BHA-800"), (160, 1, "BHA-1600"), (80, 1, "BHA-3200")):
        bha.HOP = hop
        nodes, nf = bha.encode(x, cb1, cb2, every)
        L, E, F, V = bha.decode_params(nodes, cb1, cb2, nf, every)
        y = bha.synth(L, E, F, V)
        bha.HOP = 160
        bha.write_wav(f"{OUT}/{label}.wav", y)
        rows.append((label, len(nodes) * 16 / secs, bha.mcd(x, y), snr_worst(x, y)[0], None))
        print(rows[-1], flush=True)
    # ladder 2: the wave, with the promise
    for X in (2000, 1000, 500, 250, 120):
        stream, y, w = bha_w(x, X)
        bps = len(stream) * 8 / secs
        label = f"BHA-W {bps / 1000:.0f}k (X={X})"
        bha.write_wav(f"{OUT}/BHA-W_{bps / 1000:.0f}k.wav", y)
        rows.append((label, bps, bha.mcd(x, y), snr_worst(x, y)[0], w))
        print(rows[-1], flush=True)
    # Opus
    for k in (6, 8, 12, 16, 24, 32):
        best = None
        for app in ("voip", "audio"):                      # give Opus its better mode at each bitrate
            size, y = opus(x, k, app)
            m = bha.mcd(x, y)
            if best is None or m < best[1]:
                best = (size, m, y, app)
        size, m, y, app = best
        bha.write_wav(f"{OUT}/Opus_{k}k.wav", y)
        s_, w = snr_worst(x, y)
        rows.append((f"Opus {k}k ({app})", size * 8 / secs, m, s_, w))
        print(rows[-1], flush=True)
    out = ["BHA: what happens when we up the quality?  (24 s voice memo, 8 kHz)", "",
           f"{'coder':<24}{'bit/s':>8}{'MCD':>7}{'SNR dB':>8}{'worst sample error':>20}",
           f"{'':<24}{'':>8}{'lower':>7}{'higher':>8}{'(out of 32768)':>20}"]
    for r in sorted(rows, key=lambda r: r[1]):
        out.append(f"{r[0]:<24}{r[1]:>8,.0f}{r[2]:>7.2f}{r[3]:>8.1f}{(f'{r[4]:,}' if r[4] is not None else '-'):>20}")
    out += ["", "MCD = how close the TONE is (lower = closer). SNR = how close the actual WAVE is (higher = closer).",
            "BHA-W: every sample is GUARANTEED within X of the original; checked, and the decoder rebuilds it exactly.",
            "Opus doesn't promise anything per sample: it shapes its errors so ears don't notice them.",
            f"WAV files to listen to: {OUT}/"]
    open("bha_hq_results.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
