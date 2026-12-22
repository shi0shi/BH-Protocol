#!/usr/bin/env python3
"""
bha.py - BHA (Black Hole Audio) v1: a voice coder made of BH nodes.

Every 20 ms the sender measures (Shio's BHA design):
  pitch    how fast the voice buzzes (7 bits; 0 = no buzz, e.g. "s", "f", breath)
  volume   loudness in 2 dB steps (5 bits)
  hiss     for 3 frequency bands (0-1, 1-2, 2-4 kHz): buzz or hiss? (3 bits) - the "hiss library"
  tone     the shape of the mouth/throat filter, as a POINTER into a learned library of 1,024 tone
           shapes + a 32-entry fine-tune library (15 bits). The libraries are learned ONLY from other
           people's speech (Codec2's test recordings + the Free Spoken Digit Dataset), never this memo.
  = 2 STACK nodes per 20 ms = 1,600 bit/s.  BHA-800: send every other frame; the receiver regrows the
  frame in between (smooth blend), = 800 bit/s.
The receiver rebuilds the voice: a buzz at the pitch (or hiss, per band) is shaped by the tone filter
and set to the volume.

Compared with Codec2 (the open-source low-bitrate voice codec used on ham radio, 700-3,200 bit/s)
and Opus at 6 kbit/s. Quality: mel-cepstral distortion (MCD, lower = closer to the original voice;
a standard score for voice coders), plus the WAV files to listen to.
Run: python3 bha.py
"""
import glob
import os
import wave

import numpy as np
from scipy import signal
from scipy.cluster.vq import kmeans2

FS, HOP, WIN, ORDER = 8000, 160, 240, 10
PRE = 0.9
F0_LO, F0_HI = 60.0, 400.0
BANDS = [(60, 1000), (1000, 2000), (2000, 3900)]
WINDOW = np.hamming(WIN)

# ---------------------------------------------------------------------------- audio io
def read_wav(path):
    w = wave.open(path)
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768
    if w.getnchannels() > 1:
        x = x.reshape(-1, w.getnchannels()).mean(1)
    sr = w.getframerate()
    if sr != FS:
        g = np.gcd(sr, FS)
        x = signal.resample_poly(x, FS // g, sr // g)
    return x

def read_raw(path):
    return np.fromfile(path, np.int16).astype(float) / 32768

def write_wav(path, x):
    y = np.clip(np.rint(x * 32767), -32768, 32767).astype(np.int16)
    w = wave.open(path, "wb")
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(FS)
    w.writeframes(y.tobytes())
    w.close()

# ---------------------------------------------------------------------------- tone (LPC <-> LSF)
def levinson(r, p):
    a = np.zeros(p + 1); a[0] = 1.0
    e = r[0]
    for i in range(1, p + 1):
        k = -(r[i] + a[1:i] @ r[i - 1:0:-1]) / e
        a[1:i + 1] = a[1:i + 1] + k * a[i - 1::-1][:i]
        e *= 1 - k * k
    return a

def lpc(frame):
    x = frame * WINDOW
    r = np.correlate(x, x, "full")[WIN - 1:WIN + ORDER]
    r[0] = r[0] * 1.0001 + 1e-9
    r *= np.exp(-0.5 * (2 * np.pi * 60 / FS * np.arange(ORDER + 1)) ** 2)   # lag window (smoother)
    a = levinson(r, ORDER)
    return a * 0.994 ** np.arange(ORDER + 1)                                  # bandwidth expansion

def lpc_to_lsf(a):
    p = np.r_[a, 0] + np.r_[0, a[::-1]]
    q = np.r_[a, 0] - np.r_[0, a[::-1]]
    ang = np.r_[np.angle(np.roots(p)), np.angle(np.roots(q))]
    w = np.sort(ang[(ang > 1e-4) & (ang < np.pi - 1e-4)])
    return w if len(w) == ORDER else np.linspace(0.2, 2.9, ORDER)

def lsf_to_lpc(w):
    w = np.sort(np.clip(w, 0.01, np.pi - 0.01))
    for i in range(1, ORDER):                                                 # keep them apart (stable)
        w[i] = max(w[i], w[i - 1] + 0.02)
    p, q = np.array([1.0]), np.array([1.0])
    for i in range(0, ORDER, 2):
        p = np.convolve(p, [1, -2 * np.cos(w[i]), 1])
        q = np.convolve(q, [1, -2 * np.cos(w[i + 1]), 1])
    p = np.convolve(p, [1, 1]); q = np.convolve(q, [1, -1])
    return ((p + q) / 2)[:ORDER + 1]

# ---------------------------------------------------------------------------- analysis
def nccf(x, lo, hi):
    seg = x[:HOP]
    e0 = seg @ seg + 1e-12
    out = np.zeros(hi + 1)
    for t in range(lo, hi + 1):
        s2 = x[t:t + HOP]
        out[t] = (seg @ s2) / np.sqrt(e0 * (s2 @ s2) + 1e-12)
    return out

def analyse(x):
    """Per 20 ms frame: lsf (10), energy dB, f0 (0 = unvoiced), band voicing (3)."""
    n = len(x) // HOP
    xp = np.r_[x[0], x[1:] - PRE * x[:-1]]
    pad = np.r_[np.zeros(WIN), xp, np.zeros(2 * WIN + 400)]
    raw = np.r_[np.zeros(WIN), x, np.zeros(2 * WIN + 400)]
    lp = signal.sosfiltfilt(signal.butter(6, 900, fs=FS, output="sos"), raw)
    bands = [signal.sosfiltfilt(signal.butter(4, b, btype="band", fs=FS, output="sos"), raw) for b in BANDS]
    lo, hi = int(FS / F0_HI), int(FS / F0_LO)
    L, E, F, V = [], [], [], []
    for i in range(n):
        c = WIN + i * HOP + HOP // 2                       # frame centre
        L.append(lpc_to_lsf(lpc(pad[c - WIN // 2:c + WIN // 2])))
        fr = pad[c - HOP // 2:c + HOP // 2]                # volume measured on the same boosted signal the tone shapes
        E.append(10 * np.log10(np.mean(fr ** 2) + 1e-10))
        r = nccf(lp[c - HOP // 2:], lo, hi)
        best = lo + int(np.argmax(r[lo:]))
        peak = r[best]
        for t in range(lo, best):                          # prefer the shortest lag that is nearly as good (no octave errors)
            if r[t] > 0.85 * peak and r[t] >= r[max(lo, t - 1)] and r[t] >= r[min(hi, t + 1)]:
                best = t
                break
        voiced = peak > 0.5 and E[-1] > -60
        F.append(FS / best if voiced else 0.0)
        bv = []
        for b in bands:
            seg = b[c - HOP // 2:]
            if voiced:
                s1, s2 = seg[:HOP], seg[best:best + HOP]
                bv.append(float((s1 @ s2) / np.sqrt((s1 @ s1) * (s2 @ s2) + 1e-12)) > 0.45)
            else:
                bv.append(False)
        bv[0] = voiced
        V.append(bv)
    F = np.array(F)
    sm = F.copy()                                          # median smoothing of the pitch track
    for i in range(1, n - 1):
        trio = F[i - 1:i + 2]
        if trio.min() > 0:
            sm[i] = np.median(trio)
    return np.array(L), np.array(E), sm, np.array(V, bool)

# ---------------------------------------------------------------------------- the libraries (learned)
def training_speech():
    xs = []
    c2 = "ext/codec2"
    for f in sorted(glob.glob(f"{c2}/raw/*.raw")):
        if "testframes" not in f:
            xs.append(read_raw(f))
    for f in sorted(glob.glob(f"{c2}/wav/*.wav")):
        xs.append(read_wav(f))
    for f in sorted(glob.glob("ext/fsdd/recordings/*.wav"))[::2]:
        xs.append(read_wav(f))
    return xs

def learn_library(cache="bha_library.npz"):
    if os.path.exists(cache):
        z = np.load(cache)
        return z["cb1"], z["cb2"]
    lsfs = []
    for x in training_speech():
        L, E, _, _ = analyse(x)
        lsfs.append(L[E > -55])
    data = np.concatenate(lsfs)
    rng = np.random.default_rng(0)
    cb1, lab = kmeans2(data, 1024, iter=25, minit="++", seed=rng)
    resid = data - cb1[lab]
    cb2, _ = kmeans2(resid, 32, iter=25, minit="++", seed=rng)
    np.savez(cache, cb1=cb1, cb2=cb2, n=len(data))
    print(f"library learned from {len(data):,} frames of other people's speech")
    return cb1, cb2

# ---------------------------------------------------------------------------- BH nodes
def f0_code(f):
    if f <= 0:
        return 0
    return int(np.clip(np.rint(1 + 126 * np.log(f / F0_LO) / np.log(F0_HI / F0_LO)), 1, 127))

def code_f0(c):
    return 0.0 if c == 0 else F0_LO * (F0_HI / F0_LO) ** ((c - 1) / 126)

def encode(x, cb1, cb2, every=1):
    """Returns the BH node list (2 STACK nodes per sent frame)."""
    L, E, F, V = analyse(x)
    nodes = []
    for i in range(0, len(L), every):
        d1 = ((cb1 - L[i]) ** 2).sum(1)
        i1 = int(np.argmin(d1))
        i2 = int(np.argmin(((cb2 - (L[i] - cb1[i1])) ** 2).sum(1)))
        pc = f0_code(F[i])
        ec = int(np.clip(np.rint((E[i] + 70) / 2), 0, 31))
        vb = int(V[i][0]) | int(V[i][1]) << 1 | int(V[i][2]) << 2
        nodes.append((i1 >> 5) << 10 | (i1 & 31) << 5 | i2)                 # node A: tone pointer
        nodes.append((pc >> 2) << 10 | ec << 5 | vb << 2 | (pc & 3))       # node B: pitch, volume, hiss
    return nodes, len(L)

def decode_params(nodes, cb1, cb2, nframes, every=1):
    sent = []
    for k in range(0, len(nodes), 2):
        a, b = nodes[k], nodes[k + 1]
        i1, i2 = (a >> 10 & 31) << 5 | (a >> 5 & 31), a & 31
        pc = (b >> 10 & 31) << 2 | (b & 3)
        ec, vb = b >> 5 & 31, b >> 2 & 7
        sent.append((cb1[i1] + cb2[i2], -70 + 2 * ec, code_f0(pc), [(vb >> j) & 1 for j in range(3)]))
    L, E, F, V = [], [], [], []
    for i in range(nframes):                               # regrow the frames that were not sent
        k, r = divmod(i, every)
        A = sent[min(k, len(sent) - 1)]
        B = sent[min(k + 1, len(sent) - 1)]
        t = r / every
        L.append((1 - t) * A[0] + t * B[0])
        E.append((1 - t) * A[1] + t * B[1])
        if A[2] > 0 and B[2] > 0:
            F.append(np.exp((1 - t) * np.log(A[2]) + t * np.log(B[2])))
        else:
            F.append(A[2] if t < 0.5 else B[2])
        V.append(A[3] if t < 0.5 else B[3])
    return np.array(L), np.array(E), np.array(F), np.array(V)

# ---------------------------------------------------------------------------- synthesis
def synth(L, E, F, V, seed=0):
    rng = np.random.default_rng(seed)
    SUB = 40                                               # 5 ms steps: smooth changes
    n = len(L)
    band_sos = [signal.butter(4, b, btype="band", fs=FS, output="sos") for b in BANDS]
    out = np.zeros(n * HOP)
    zi = np.zeros(ORDER)
    phase, prev_f = 0.0, 0.0
    pulse_buf, noise_buf = np.zeros(n * HOP), rng.normal(0, 1, n * HOP)
    f_track = np.zeros(n * HOP)
    for i in range(n):                                     # 1. the buzz (pulse train at the pitch)
        f_next = F[i + 1] if i + 1 < n else F[i]
        for s in range(HOP):
            t = s / HOP
            f = F[i] if F[i] > 0 else 0
            if F[i] > 0 and f_next > 0:
                f = F[i] * (f_next / F[i]) ** t
            f_track[i * HOP + s] = f
            if f > 0:
                phase += f / FS
                if phase >= 1:
                    phase -= 1
                    pulse_buf[i * HOP + s] = np.sqrt(FS / f)
    # 2. mix buzz and hiss per band (the hiss library)
    exc = np.zeros(n * HOP)
    vmask = np.repeat(V.astype(float), HOP, axis=0)
    vmask = signal.lfilter([0.1], [1, -0.9], vmask, axis=0)  # soft switch
    for j, sos in enumerate(band_sos):
        exc += signal.sosfilt(sos, pulse_buf) * vmask[:, j] + signal.sosfilt(sos, noise_buf) * (1 - vmask[:, j])
    # 3. shape with the tone filter, set the volume, 5 ms at a time
    for i in range(n):
        for s0 in range(0, HOP, SUB):
            t = (s0 + SUB / 2) / HOP
            j = min(i + 1, n - 1)
            lsf = (1 - t) * L[i] + t * L[j] if t > 0.5 else L[i] * (1.5 - t) + L[max(i - 1, 0)] * (t - 0.5)
            lsf = (1 - t) * L[i] + t * L[j]
            a = lsf_to_lpc(lsf)
            e = exc[i * HOP + s0:i * HOP + s0 + SUB]
            y, zi = signal.lfilter([1.0], a, e, zi=zi)
            target = 10 ** (((1 - t) * E[i] + t * E[j]) / 20)
            seg_rms = np.sqrt(np.mean(y ** 2)) + 1e-9
            g = target / seg_rms
            g = min(g, 50.0)
            out[i * HOP + s0:i * HOP + s0 + SUB] = y * g
            zi = zi * 1.0
    y = signal.lfilter([1.0], [1, -PRE], out)              # undo the treble boost (once)
    return y / max(1.0, np.abs(y).max() / 0.95)

# ---------------------------------------------------------------------------- quality score
def mel_cepstra(x, hop=40):
    """Mel cepstrum (12 coefficients, log-amplitude scale) every 5 ms, plus frame loudness."""
    from scipy.fft import dct
    nfft = 256
    f, t, S = signal.stft(x, FS, nperseg=WIN, noverlap=WIN - hop, nfft=nfft, boundary=None, padded=False)
    P = np.abs(S) ** 2
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    edges = 700 * (10 ** (np.linspace(mel(0), mel(4000), 26) / 2595) - 1)
    fb = np.zeros((24, len(f)))
    for m in range(24):
        l, c, r = edges[m:m + 3]
        fb[m] = np.clip(np.minimum((f - l) / (c - l), (r - f) / (r - c)), 0, None)
    loga = 0.5 * np.log(fb @ P + 1e-10)                    # log amplitude per mel band
    c = dct(loga, type=2, axis=0) / 24                     # ~ cosine-series coefficients
    return c[1:13].T, 10 * np.log10(P.sum(0) + 1e-12)

def mcd(ref, y):
    """Mel-cepstral distortion in dB on the usual scale; the output is lined up by its spectrum
    (voice coders don't keep the exact wave shape), best shift within +-100 ms."""
    cr, er = mel_cepstra(ref)
    cy, _ = mel_cepstra(y)
    act = er > er.max() - 35
    best = None
    for s in range(-20, 21):
        idx = np.arange(len(cr)) + s
        ok = act & (idx >= 0) & (idx < len(cy))
        d = cr[ok] - cy[idx[ok]]
        v = float(np.mean(10 / np.log(10) * np.sqrt(2 * (d ** 2).sum(1))))
        best = v if best is None or v < best else best
    return best

# ---------------------------------------------------------------------------- run
def main():
    x = read_wav("memo8k.wav")
    cb1, cb2 = learn_library()
    os.makedirs("out", exist_ok=True)
    rows = []
    for every, label in ((1, "BHA-1600"), (2, "BHA-800")):
        nodes, nf = encode(x, cb1, cb2, every)
        L, E, F, V = decode_params(nodes, cb1, cb2, nf, every)
        y = synth(L, E, F, V)
        write_wav(f"out/{label}.wav", y)
        bits = len(nodes) * 16
        rows.append((label, bits / (len(x) / FS), len(nodes) * 2, mcd(x, y)))
    for m in ("3200", "1600", "1300", "1200", "700C"):
        y = read_raw(f"out/c2_{m}.raw")
        nbytes = os.path.getsize(f"out/c2_{m}.bit")
        rows.append((f"Codec2 {m}", nbytes * 8 / (len(x) / FS), nbytes, mcd(x, y)))
    y = read_wav("out/opus_6k.wav")
    rows.append(("Opus 6k", 6000, 6000 * len(x) / FS / 8, mcd(x, y)))
    print(f"\nYour 24 s voice memo, coded each way:\n")
    print(f"{'coder':<14}{'bit/s':>8}{'bytes':>9}{'MCD (dB, lower = closer)':>27}")
    for r in sorted(rows, key=lambda r: r[1]):
        print(f"{r[0]:<14}{r[1]:>8.0f}{r[2]:>9.0f}{r[3]:>27.2f}")
    print("\nWAV files to listen to are in out/ (BHA-800.wav, BHA-1600.wav, codec2_*.wav, opus_6k.wav)")

if __name__ == "__main__":
    main()
