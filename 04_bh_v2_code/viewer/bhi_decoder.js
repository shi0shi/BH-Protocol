/* bhi_decoder.js - .bhi decoder in plain JavaScript (Oct 21, 2026). Mirrors bhcore.c + bhi2.py + bh_grain.py +
 * bh_teacher_np.py exactly (integer maths only), so the browser shows the very same pixels as the Python tools.
 * Works in a web page (window.BHI) and in node (require). No libraries.
 *
 * BHI.decode(Uint8Array file, models) -> {width, height, channels, rgba (Uint8ClampedArray), known (Uint8Array),
 *     fixed (Uint8Array: 1 where the promise layer changed a pixel), promise, look, info, error}
 * models: array of {id: hex sha256, bytes: Uint8Array} (teacher model files the user dropped in)
 */
(function (root) {
  "use strict";
  // ------------------------------------------------------------------ CRC-32 + SHA-256
  const CRC = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; CRC[n] = c >>> 0; }
  function crc32(b, s, e) { let c = 0xFFFFFFFF; for (let i = s; i < e; i++) c = CRC[(c ^ b[i]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }
  const K256 = new Uint32Array([0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2]);
  function sha256hex(msg) {
    const l = msg.length, nb = ((l + 9 + 63) >> 6) << 6, m = new Uint8Array(nb); m.set(msg); m[l] = 0x80;
    const bits = l * 8; for (let i = 0; i < 8; i++) m[nb - 1 - i] = Math.floor(bits / Math.pow(2, 8 * i)) & 255;
    const H = new Uint32Array([0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19]), w = new Uint32Array(64);
    const r = (x, n) => (x >>> n) | (x << (32 - n));
    for (let o = 0; o < nb; o += 64) {
      for (let i = 0; i < 16; i++) w[i] = (m[o + 4 * i] << 24) | (m[o + 4 * i + 1] << 16) | (m[o + 4 * i + 2] << 8) | m[o + 4 * i + 3];
      for (let i = 16; i < 64; i++) { const s0 = r(w[i - 15], 7) ^ r(w[i - 15], 18) ^ (w[i - 15] >>> 3), s1 = r(w[i - 2], 17) ^ r(w[i - 2], 19) ^ (w[i - 2] >>> 10); w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0; }
      let [a, b, c, d, e, f, g, h] = H;
      for (let i = 0; i < 64; i++) {
        const t1 = (h + (r(e, 6) ^ r(e, 11) ^ r(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i]) >>> 0, t2 = ((r(a, 2) ^ r(a, 13) ^ r(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) >>> 0;
        h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
      }
      H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
    return Array.from(H, v => (v >>> 0).toString(16).padStart(8, "0")).join("");
  }
  const u32 = (b, p) => ((b[p] << 24) | (b[p + 1] << 16) | (b[p + 2] << 8) | b[p + 3]) >>> 0;
  const u16 = (b, p) => (b[p] << 8) | b[p + 1];

  // ------------------------------------------------------------------ range decoder (two-speed odds)
  function Dec(buf, start, len) {
    this.b = buf; this.p = start; this.end = start + len; this.range = 0xFFFFFFFF; this.code = 0;
    for (let i = 0; i < 5; i++) this.code = (this.code * 256 + this.get()) % 4294967296;
  }
  Dec.prototype.get = function () { return this.p < this.end ? this.b[this.p++] : 0; };
  Dec.prototype.bit = function (P, i) {           // P: Uint16Array of (a, b) pairs, i: pair index
    const a = P[2 * i], b = P[2 * i + 1], pr = (a + b) >>> 1;
    const bound = (this.range >>> 16) * pr; let bit;
    if (this.code < bound) { this.range = bound; bit = 0; P[2 * i] = a + ((65536 - a) >> 4); P[2 * i + 1] = b + ((65536 - b) >> 7); }
    else { this.code -= bound; this.range -= bound; bit = 1; P[2 * i] = a - (a >> 4); P[2 * i + 1] = b - (b >> 7); }
    while (this.range < 16777216) { this.range = this.range * 256; this.code = this.code * 256 + this.get(); }
    return bit;
  };
  function odds(n) { const P = new Uint16Array(2 * n); P.fill(32768); return P; }
  /* unsigned number: unary exponent (ue: base index, nue contexts) + mantissa (um base, k*nue + i) */
  function cuint(d, UE, ueo, nue, UM, umo) {
    let k = 0;
    while (k < 24 && d.bit(UE, ueo + (k < nue - 1 ? k : nue - 1))) k++;
    let v = 1;
    for (let i = k - 1; i >= 0; i--) v = v * 2 + d.bit(UM, umo + (k < nue ? k : nue - 1) * nue + (i < nue ? i : nue - 1));
    return v - 1;
  }
  const clamp255 = v => v < 0 ? 0 : v > 255 ? 255 : v;
  const fdiv = (a, b) => Math.floor(a / b);
  function med3(a, b, c) { const mx = a > b ? a : b, mn = a < b ? a : b; if (c >= mx) return mn; if (c <= mn) return mx; return a + b - c; }

  // ------------------------------------------------------------------ pixel / fix-up layer (bhp_decode)
  const NCLS = 16, NK = 14, NBG = 4, NPRED = 8, NBIAS = 125;
  const F_BOND = 1, F_SPATIAL = 2, F_BLOCKSKIP = 4, F_CARRY_STATE = 8, F_CARRY_ROW = 16, F_HIDDEN = 32, F_NOBLEND = 64, F_NOBIAS = 128;
  const F_MATCH = 256, F_MATCH0 = 512, F_MATCHPX = 1024, MBITS = 20;    // Oct 22: match memory (screens), same maths as bhcore.c
  const CLS_T = [0, 1, 2, 4, 6, 9, 13, 18, 25, 35, 50, 70, 100, 140, 200];
  const clsOf = v => { for (let i = 0; i < NCLS - 1; i++) if (v <= CLS_T[i]) return i; return NCLS - 1; };
  const q5 = (d, t1, t2) => d < -t2 ? 0 : d < -t1 ? 1 : d <= t1 ? 2 : d <= t2 ? 3 : 4;
  const iabs = Math.abs;
  const ORDER3 = [1, 0, 2];

  function pixelDecode(strips, w, h, ch, X, flags, srows, base, hint) {
    if (srows <= 0 || srows > h) srows = h;
    if (ch === 1) flags &= ~F_BOND;
    const step = 2 * X + 1, n = w * h * ch, baseOn = base !== null;
    const rec = new Uint8Array(n), known = new Uint8Array(w * h);
    const E = new Int32Array(n), sq = new Int32Array(n), sg = new Int8Array(n);
    const perr = new Uint16Array(2 * w * ch * NPRED);
    const nbx = (w + 7) >> 3, bflag = new Uint8Array(nbx * ((h + 7) >> 3));
    let M = null; const bsum = new Int32Array(3 * NBIAS), bcnt = new Int32Array(3 * NBIAS);
    const matchOn = (flags & (F_MATCH | F_MATCH0 | F_MATCHPX)) !== 0, mthr = (flags & F_MATCH0) ? 0 : 1, matchPx = (flags & F_MATCHPX) !== 0;
    const mtab = matchOn ? new Uint32Array(1 << MBITS) : null, mconf = matchOn ? new Uint8Array(1 << MBITS) : null;
    const mval = matchOn ? new Int16Array(n) : null;
    let MZ = null;
    function reset() {
      M = { zero: odds(3 * NCLS * NBG * 2), ue: odds(3 * NCLS * NK), um: odds(3 * NK * NK), sign: odds(3 * 2 * 9), blk: odds(4) };
      bsum.fill(0); bcnt.fill(0);
      if (matchOn) { mtab.fill(0); mconf.fill(0); }
      MZ = odds(3 * 4 * NBG);
    }
    const dflt = baseOn ? 0 : 128, t1 = step + 1, t2 = 4 * step + 8;
    const p = new Array(NPRED);
    function strip(d, y0, y1, topEdge) {
      for (let y = y0; y < y1; y++) {
        const top = (y === 0) || (topEdge && y === y0);
        const have2 = !top && !(y - 1 === 0) && !(topEdge && y - 1 === y0);
        const pc = (y & 1) * w * ch * NPRED, pu = ((y + 1) & 1) * w * ch * NPRED;
        if ((flags & F_BLOCKSKIP) && ((y - y0) % 8 === 0)) {
          const by = y >> 3;
          for (let bx = 0; bx < nbx; bx++) {
            const l = bx ? bflag[by * nbx + bx - 1] : 0;
            const u = (by > 0 && !(topEdge && y === y0)) ? bflag[(by - 1) * nbx + bx] : 0;
            bflag[by * nbx + bx] = d.bit(M.blk, l + 2 * u);
          }
        }
        for (let x = 0; x < w; x++) {
          let gq = 0, gsq = 0;
          const skip = (flags & F_BLOCKSKIP) ? bflag[(y >> 3) * nbx + (x >> 3)] : 0;
          for (let oi = 0; oi < ch; oi++) {
            const k = ch === 3 ? ORDER3[oi] : 0, cm = ch === 3 ? oi : 0;
            const i = (y * w + x) * ch + k;
            const cval = baseOn ? base[i] : 0;
            const dif = (flags & F_BOND) && cm > 0;
            const EV = (xx, yy) => E[(yy * w + xx) * ch + k] - (dif ? E[(yy * w + xx) * ch + 1] : 0);
            let A, B, C, D, NN, WW;
            if (top) { A = x ? EV(x - 1, y) : (dif ? 0 : dflt); B = C = D = A; NN = A; }
            else {
              B = EV(x, y - 1); A = x ? EV(x - 1, y) : B; C = x ? EV(x - 1, y - 1) : B;
              D = (x + 1 < w) ? EV(x + 1, y - 1) : B; NN = have2 ? EV(x, y - 2) : B;
            }
            WW = x > 1 ? EV(x - 2, y) : A;
            let pe = 0, mh = 0;
            const spatial = !baseOn || (flags & F_SPATIAL);
            if (matchOn) {       // match memory: same neighbourhood seen before (this strip) -> what came next there
              let hh = Math.imul(A & 1023, 0x9E3779B1);
              hh = Math.imul(hh ^ (B & 1023), 0x85EBCA77); hh = Math.imul(hh ^ (C & 1023), 0xC2B2AE3D);
              hh = Math.imul(hh ^ (D & 1023), 0x27D4EB2F); hh = Math.imul(hh ^ (WW & 1023), 0x165667B1);
              hh = Math.imul(hh ^ (NN & 1023), 0x9E3779B1); hh = Math.imul(hh ^ k, 0x85EBCA77);
              mh = ((hh ^ (hh >>> 15)) >>> 0) >>> (32 - MBITS);
              if (matchPx) {     // whole-pixel neighbourhood: all channels around + this pixel's channels already sent
                hh = (0x12345 + Math.imul(k, 0x9E3779B1)) | 0;
                for (let c2 = 0; c2 < ch; c2++) {
                  const a_ = x ? E[(y * w + x - 1) * ch + c2] : 0;
                  const b_ = !top ? E[((y - 1) * w + x) * ch + c2] : a_;
                  const c_ = (!top && x) ? E[((y - 1) * w + x - 1) * ch + c2] : b_;
                  const d_ = (!top && x + 1 < w) ? E[((y - 1) * w + x + 1) * ch + c2] : b_;
                  const e_ = x > 1 ? E[(y * w + x - 2) * ch + c2] : a_;
                  hh = Math.imul(hh ^ (a_ & 1023), 0x85EBCA77); hh ^= hh >>> 13;
                  hh = Math.imul(hh ^ (b_ & 1023), 0xC2B2AE3D); hh ^= hh >>> 13;
                  hh = Math.imul(hh ^ (c_ & 1023), 0x27D4EB2F); hh ^= hh >>> 13;
                  hh = Math.imul(hh ^ (d_ & 1023), 0x165667B1); hh ^= hh >>> 13;
                  hh = Math.imul(hh ^ (e_ & 1023), 0x9E3779B1); hh ^= hh >>> 13;
                }
                if (ch === 3) for (let oj = 0; oj < oi; oj++) { hh = Math.imul(hh ^ (E[(y * w + x) * ch + ORDER3[oj]] & 1023), 0x85EBCA77); hh ^= hh >>> 13; }
                mh = ((hh ^ (hh >>> 15)) >>> 0) >>> (32 - MBITS);
              }
            }
            if (spatial) {
              p[0] = A; p[1] = B; p[2] = A + B - C; p[3] = med3(A, B, C); p[4] = A + D - B; p[5] = (A + D + 1) >> 1; p[6] = 2 * B - NN; p[7] = 2 * A - WW;
              if ((flags & F_NOBLEND) || dif) pe = p[3];
              else {
                let num = 0, den = 0;
                for (let j = 0; j < NPRED; j++) {
                  let e = 0;
                  if (x) e += 2 * perr[pc + ((x - 1) * ch + k) * NPRED + j];
                  if (!top) {
                    e += 2 * perr[pu + (x * ch + k) * NPRED + j];
                    if (x) e += perr[pu + ((x - 1) * ch + k) * NPRED + j];
                    if (x + 1 < w) e += perr[pu + ((x + 1) * ch + k) * NPRED + j];
                  }
                  const wt = Math.floor(1073741824 / ((e + 1) * (e + 1)));
                  num += wt * p[j]; den += wt;
                }
                pe = fdiv(2 * num + den, 2 * den);
              }
            }
            const bctx = (q5(D - B, t1, t2) * 5 + q5(B - C, t1, t2)) * 5 + q5(C - A, t1, t2);
            const bi = cm * NBIAS + bctx;
            if (spatial && !(flags & F_NOBIAS) && bcnt[bi] > 0) pe += fdiv(2 * bsum[bi] + bcnt[bi], 2 * bcnt[bi]);
            let mc = -1, mpred = 0;
            if (matchOn && mtab[mh]) { mpred = mval[mtab[mh] - 1]; if (mconf[mh] >= mthr) { mc = mconf[mh]; pe = mpred; } }
            const eg = dif ? E[(y * w + x) * ch + 1] : 0;
            const pred = clamp255(cval + pe + eg);
            let sA = 0, sB = 0, sC = 0, sD = 0;
            const SQ = (xx, yy) => sq[(yy * w + xx) * ch + k];
            if (x) sA = SQ(x - 1, y);
            if (!top) { sB = SQ(x, y - 1); sC = x ? SQ(x - 1, y - 1) : sB; sD = (x + 1 < w) ? SQ(x + 1, y - 1) : sB; }
            else { sB = sC = sD = sA; }
            let eps = 2 * sA + 2 * sB + sC + sD + iabs(A - C) + iabs(B - C) + iabs(B - D);
            if ((flags & F_BOND) && cm > 0) eps += 2 * gsq;
            const cls = clsOf(Math.floor(eps / step));
            let sa = 0, sb = 0;
            if (x) sa = sg[(y * w + x - 1) * ch + k];
            if (!top) sb = sg[((y - 1) * w + x) * ch + k];
            const sctx = (sa + 1) * 3 + (sb + 1);
            let bg = 0;
            if (baseOn) {
              const xl = x ? x - 1 : x, xr = x + 1 < w ? x + 1 : x, yu = y ? y - 1 : y, yd = y + 1 < h ? y + 1 : y;
              const g = iabs(base[(y * w + xr) * ch + k] - base[(y * w + xl) * ch + k]) + iabs(base[(yd * w + x) * ch + k] - base[(yu * w + x) * ch + k]);
              bg = g < 8 ? 0 : g < 24 ? 1 : g < 64 ? 2 : 3;
            }
            let hb = 0;
            if ((flags & F_BOND) && cm > 0) hb = gq; else if (hint) hb = hint[i] !== 0 ? 1 : 0;
            let q = 0;
            if (!skip) {
              const nz = mc >= 0 ? d.bit(MZ, (cm * 4 + mc) * NBG + bg) : d.bit(M.zero, ((cm * NCLS + cls) * NBG + bg) * 2 + hb);
              if (nz) {
                const u = cuint(d, M.ue, (cm * NCLS + cls) * NK, NK, M.um, cm * NK * NK) + 1;
                const neg = d.bit(M.sign, (cm * 2 + (cls > 5 ? 1 : 0)) * 9 + sctx);
                q = neg ? -u : u;
              }
            }
            const r = clamp255(pred + q * step);
            rec[i] = r;
            const Ev = r - cval; E[i] = Ev;
            const Dv = Ev - eg, sur = r - pred;
            sq[i] = iabs(sur); sg[i] = q > 0 ? 1 : q < 0 ? -1 : 0;
            if (spatial) {
              const pp = pc + (x * ch + k) * NPRED;
              for (let j = 0; j < NPRED; j++) { const dd = iabs(Dv - p[j]); perr[pp + j] = dd > 65535 ? 65535 : dd; }
              if (!(flags & F_NOBIAS)) {
                bsum[bi] += sur; bcnt[bi]++;
                if (bcnt[bi] >= 64) { bsum[bi] = Math.trunc(bsum[bi] / 2); bcnt[bi] = 32; }
              }
            }
            if (matchOn) {
              if (mtab[mh]) mconf[mh] = Dv === mpred ? (mconf[mh] < 3 ? mconf[mh] + 1 : 3) : 0;
              mval[i] = Dv; mtab[mh] = i + 1;
            }
            if (cm === 0) { gq = q !== 0 ? 1 : 0; gsq = iabs(sur); }
          }
        }
      }
    }
    const nstrip = Math.ceil(h / srows);
    const linked = (flags & (F_CARRY_STATE | F_CARRY_ROW)) !== 0, hidden = (flags & F_HIDDEN) !== 0;
    let chain = false, bad = 0;
    for (let st = 0; st < nstrip; st++) {
      const y0 = st * srows, y1 = Math.min(h, y0 + srows), s = strips[st];
      let ok = !!s;
      if (linked && chain && !hidden) ok = false;
      if (!ok) {
        bad++; chain = true;
        for (let y = y0; y < y1; y++) for (let x = 0; x < w; x++) {
          known[y * w + x] = 0;
          for (let k = 0; k < ch; k++) { const i = (y * w + x) * ch + k; rec[i] = baseOn ? base[i] : 128; E[i] = 0; sq[i] = 0; sg[i] = 0; }
        }
        continue;
      }
      if (st === 0 || !(flags & F_CARRY_STATE)) reset();
      if (st === 0 || !(flags & F_CARRY_ROW)) perr.fill(0);
      strip(new Dec(s.buf, s.off, s.len), y0, y1, !(flags & F_CARRY_ROW));
      known.fill(1, y0 * w, y1 * w);
    }
    return { rec, known, bad };
  }

  // ------------------------------------------------------------------ wavelet base (bhw_decode)
  const LA = -6497, LB = -217, LG = 3616, LD = 1817;
  const lift = (c, a, b) => Math.floor((c * (a + b) + 2048) / 4096);
  function inv1(x, off, n, st, tmp) {
    if (n < 2) return;
    const X = i => x[off + i * st], S = (i, v) => { x[off + i * st] = v; };
    const nl = (n + 1) >> 1;
    for (let i = 0; i < n; i++) tmp[i] = X((i & 1) ? nl + (i >> 1) : (i >> 1));
    for (let i = 0; i < n; i++) S(i, tmp[i]);
    for (let i = 0; i < n; i += 2) S(i, X(i) - lift(LD, i ? X(i - 1) : X(i + 1), i + 1 < n ? X(i + 1) : X(i - 1)));
    for (let i = 1; i < n; i += 2) S(i, X(i) - lift(LG, X(i - 1), i + 1 < n ? X(i + 1) : X(i - 1)));
    for (let i = 0; i < n; i += 2) S(i, X(i) - lift(LB, i ? X(i - 1) : X(i + 1), i + 1 < n ? X(i + 1) : X(i - 1)));
    for (let i = 1; i < n; i += 2) S(i, X(i) - lift(LA, X(i - 1), i + 1 < n ? X(i + 1) : X(i - 1)));
  }
  function idwt2(p, w, h, levels) {
    const tmp = new Int32Array(Math.max(w, h)), ws = [w], hs = [h];
    for (let l = 1; l <= levels; l++) { ws.push((ws[l - 1] + 1) >> 1); hs.push((hs[l - 1] + 1) >> 1); }
    for (let l = levels - 1; l >= 0; l--) {
      for (let x = 0; x < ws[l]; x++) inv1(p, x, hs[l], w, tmp);
      for (let y = 0; y < hs[l]; y++) inv1(p, y * w, ws[l], 1, tmp);
    }
  }
  const WNZ = 16, WNM = 6, WNG = 6;
  const WZ_T = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 90];
  function wModel() {
    return { z: odds(WNG * WNZ), mu: odds(WNG * WNM * 15), eu: odds(WNG * NK), em: odds(WNG * NK * NK), sg: odds(WNG * 3 * 9),
      llz: odds(3 * 8), llu: odds(3 * NK), llm: odds(3 * NK * NK), lls: odds(3) };
  }
  const ab = v => v < 0 ? -v : v, mn = (a, b) => a < b ? a : b;
  function wSizes(w, h, levels) {
    const ws = [w], hs = [h];
    for (let l = 1; l <= levels; l++) { ws.push((ws[l - 1] + 1) >> 1); hs.push((hs[l - 1] + 1) >> 1); }
    return [ws, hs];
  }
  function wLL(d, M, qp, w, ws, hs, levels, cc) {
    const lw = ws[levels], lh = hs[levels];
    for (let y = 0; y < lh; y++) for (let x = 0; x < lw; x++) {
      const A = x ? qp[y * w + x - 1] : (y ? qp[(y - 1) * w + x] : 0);
      const B = y ? qp[(y - 1) * w + x] : A;
      const C = (x && y) ? qp[(y - 1) * w + x - 1] : B;
      const pred = med3(A, B, C);
      const act = ab(A - C) + ab(B - C);
      const ac = act === 0 ? 0 : act < 2 ? 1 : act < 4 ? 2 : act < 8 ? 3 : act < 16 ? 4 : act < 32 ? 5 : act < 64 ? 6 : 7;
      let r = 0;
      if (d.bit(M.llz, cc * 8 + ac)) {
        const u = cuint(d, M.llu, cc * NK, NK, M.llm, cc * NK * NK) + 1;
        r = d.bit(M.lls, cc) ? -u : u;
      }
      qp[y * w + x] = pred + r;
    }
  }
  function wLev(d, M, qp, lum, w, ws, hs, levels, cc, lev) {
    const bw = ws[lev], bh = hs[lev], fw = ws[lev - 1], fh = hs[lev - 1];
    const g = (lev === 1 ? 0 : lev === 2 ? 1 : 2) + (cc ? 3 : 0);
    for (let o = 0; o < 3; o++) {
      const x0 = (o === 0 || o === 2) ? bw : 0, y0 = (o === 1 || o === 2) ? bh : 0;
      const x1 = (o === 0 || o === 2) ? fw : bw, y1 = (o === 1 || o === 2) ? fh : bh;
      let px0 = 0, py0 = 0, pw = 0, ph = 0;
      if (lev < levels) {
        const pbw = ws[lev + 1], pbh = hs[lev + 1], pfw = ws[lev], pfh = hs[lev];
        px0 = (o === 0 || o === 2) ? pbw : 0; py0 = (o === 1 || o === 2) ? pbh : 0;
        pw = ((o === 0 || o === 2) ? pfw : pbw) - px0; ph = ((o === 1 || o === 2) ? pfh : pbh) - py0;
      }
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
        const Q = (xx, yy) => qp[yy * w + xx];
        const l = x > x0 ? ab(Q(x - 1, y)) : 0, ll = x > x0 + 1 ? ab(Q(x - 2, y)) : 0;
        const u = y > y0 ? ab(Q(x, y - 1)) : 0, uu = y > y0 + 1 ? ab(Q(x, y - 2)) : 0;
        const ul = (x > x0 && y > y0) ? ab(Q(x - 1, y - 1)) : 0, ur = (x + 1 < x1 && y > y0) ? ab(Q(x + 1, y - 1)) : 0;
        let pa = 0;
        if (pw > 0) { const bx = (x - x0) >> 1, by = (y - y0) >> 1; if (bx < pw && by < ph) pa = ab(Q(px0 + bx, py0 + by)); }
        const lu = lum ? ab(lum[y * w + x]) : 0;
        const sl = x > x0 ? Math.sign(Q(x - 1, y)) : 0, su = y > y0 ? Math.sign(Q(x, y - 1)) : 0;
        const e = 2 * mn(l, 16) + 2 * mn(u, 16) + mn(ul, 16) + mn(ur, 16) + mn(ll, 8) + mn(uu, 8) + 2 * mn(pa, 16) + 2 * mn(lu, 16);
        let zc = WNZ - 1; for (let i = 0; i < WNZ - 1; i++) if (e <= WZ_T[i]) { zc = i; break; }
        const mc = e <= 2 ? 0 : e <= 5 ? 1 : e <= 10 ? 2 : e <= 20 ? 3 : e <= 40 ? 4 : 5;
        if (!d.bit(M.z, g * WNZ + zc)) { qp[y * w + x] = 0; continue; }
        let i, v;
        for (i = 0; i < 14; i++) if (!d.bit(M.mu, (g * WNM + mc) * 15 + i)) break;
        if (i < 14) v = i; else v = 14 + cuint(d, M.eu, g * NK, NK, M.em, g * NK * NK);
        const neg = d.bit(M.sg, (g * 3 + o) * 9 + (sl + 1) * 3 + (su + 1));
        qp[y * w + x] = neg ? -(v + 1) : (v + 1);
      }
    }
  }
  function wFinish(pl, w, h, ch, levels, steps, rho, ws, hs) {
    const n = w * h;
    for (let k = 0; k < ch; k++) {
      const cc = k ? 1 : 0, st0 = cc * (1 + 3 * levels), q = pl[k];
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        let step = steps[st0], low = true;
        for (let lev = 1; lev <= levels; lev++) {
          const bw = ws[lev], bh = hs[lev];
          if (x >= bw || y >= bh) { const o = (x >= bw && y >= bh) ? 2 : (x >= bw ? 0 : 1); step = steps[st0 + 1 + (lev - 1) * 3 + o]; low = false; break; }
        }
        const qq = q[y * w + x];
        if (!qq) continue;
        const a = (qq < 0 ? -qq : qq) * 256 + (low ? 0 : rho);
        const v = Math.floor((a * step + 128) / 256);
        q[y * w + x] = qq < 0 ? -v : v;
      }
      idwt2(q, w, h, levels);
    }
    const out = new Uint8Array(n * ch), r4 = v => (v + 2) >> 2;
    for (let i = 0; i < n; i++) {
      if (ch === 1) { out[i] = clamp255(r4(pl[0][i] + 512)); continue; }
      const Y = r4(pl[0][i] + 512), Co = r4(pl[1][i]), Cg = r4(pl[2][i]);
      const t = Y - (Cg >> 1), G = Cg + t, Bc = t - (Co >> 1), R = Bc + Co;
      out[3 * i] = clamp255(R); out[3 * i + 1] = clamp255(G); out[3 * i + 2] = clamp255(Bc);
    }
    return out;
  }
  function waveletDecode(buf, off, len, w, h, ch, levels, steps, rho) {
    const d = new Dec(buf, off, len), M = wModel(), [ws, hs] = wSizes(w, h, levels), pl = [];
    for (let k = 0; k < ch; k++) pl.push(new Int32Array(w * h));
    for (let k = 0; k < ch; k++) {
      const cc = k ? 1 : 0;
      wLL(d, M, pl[k], w, ws, hs, levels, cc);
      for (let lev = levels; lev >= 1; lev--) wLev(d, M, pl[k], k ? pl[0] : null, w, ws, hs, levels, cc, lev);
    }
    return wFinish(pl, w, h, ch, levels, steps, rho, ws, hs);
  }
  // survival dial for the base: groups = [LL of every channel], then each level coarse to fine; only the first
  // ngood groups are read (the learning odds carry on from group to group), the rest stay zero (blurry but true)
  function waveletDecodeSplit(groups, ngood, w, h, ch, levels, steps, rho) {
    const M = wModel(), [ws, hs] = wSizes(w, h, levels), pl = [];
    for (let k = 0; k < ch; k++) pl.push(new Int32Array(w * h));
    for (let g = 0; g < ngood; g++) {
      const d = new Dec(groups[g].buf, groups[g].off, groups[g].len);
      for (let k = 0; k < ch; k++) {
        if (g === 0) wLL(d, M, pl[k], w, ws, hs, levels, k ? 1 : 0);
        else wLev(d, M, pl[k], k ? pl[0] : null, w, ws, hs, levels, k ? 1 : 0, levels - g + 1);
      }
    }
    return wFinish(pl, w, h, ch, levels, steps, rho, ws, hs);
  }

  // ------------------------------------------------------------------ integer map (grain levels)
  function intsDecode(buf, off, len, n, w) {
    const d = new Dec(buf, off, len);
    const z = odds(9), ue = odds(9 * NK), um = odds(NK * NK), s = odds(3), v = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      let l = 0, u = 0;
      if (w > 0) { if (i % w) l = Math.abs(v[i - 1]); if (i >= w) u = Math.abs(v[i - w]); } else if (i) l = Math.abs(v[i - 1]);
      const cx = (l === 0 ? 0 : l < 3 ? 1 : 2) * 3 + (u === 0 ? 0 : u < 3 ? 1 : 2);
      let q = 0;
      if (d.bit(z, cx)) {
        const a = cuint(d, ue, cx * NK, NK, um, 0) + 1;
        const sgc = (w > 0 && i % w) ? Math.sign(v[i - 1]) + 1 : 1;
        q = d.bit(s, sgc) ? -a : a;
      }
      v[i] = q;
    }
    return v;
  }

  // ------------------------------------------------------------------ blocks base (screen mode, Oct 22; bhi2.blocks_decode)
  function blocksDecode(b, off, len, w, h, C) {
    const N = b[off], rule = b[off + 1], by = u16(b, off + 2), bx = u16(b, off + 4);
    if (rule !== 0) throw new Error(`unknown block colour rule ${rule}: refusing (never wrong)`);
    const grid = new Int32Array(by * bx * C); let q = off + 6;
    for (let c = 0; c < C; c++) {
      const nn = u32(b, q), r = intsDecode(b, q + 4, nn, by * bx, bx); q += 4 + nn;
      const G = (y, x) => grid[(y * bx + x) * C + c];
      for (let y = 0; y < by; y++) for (let x = 0; x < bx; x++) {
        let pr;
        if (y === 0 && x === 0) pr = 128;
        else if (y === 0) pr = G(y, x - 1);
        else if (x === 0) pr = G(y - 1, x);
        else { const L = G(y, x - 1), U = G(y - 1, x), UL = G(y - 1, x - 1); pr = UL >= Math.max(L, U) ? Math.min(L, U) : (UL <= Math.min(L, U) ? Math.max(L, U) : L + U - UL); }
        grid[(y * bx + x) * C + c] = pr + r[y * bx + x];
      }
    }
    const out = new Uint8Array(w * h * C);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const g = ((((y / N) | 0) * bx) + ((x / N) | 0)) * C;
      for (let c = 0; c < C; c++) out[(y * w + x) * C + c] = clamp255(grid[g + c]);
    }
    return out;
  }

  // ------------------------------------------------------------------ Shio grain (bh_grain.apply)
  function grainApply(cur, w, h, ch, lv, gr, gc, strength, seed) {
    const W2 = w + 2, H2 = h + 2, nf = new Int32Array(W2 * H2), sm = Math.imul(seed, 0xC2B2AE3D) >>> 0;
    for (let y = 0; y < H2; y++) for (let x = 0; x < W2; x++) {
      let v = (Math.imul(x, 0x9E3779B1) ^ Math.imul(y, 0x85EBCA77) ^ sm) >>> 0;
      v = (v ^ (v >>> 16)) >>> 0; v = Math.imul(v, 0x7FEB352D) >>> 0; v = (v ^ (v >>> 15)) >>> 0;
      v = Math.imul(v, 0x846CA68B) >>> 0; v = (v ^ (v >>> 16)) >>> 0;
      nf[y * W2 + x] = ((v & 255) + ((v >>> 8) & 255) - 255) >> 1;
    }
    const out = new Uint8Array(cur.length);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const N = (dy, dx) => nf[(y + dy) * W2 + x + dx];
      const g = (N(0, 0) + 2 * N(0, 1) + N(0, 2) + 2 * N(1, 0) + 4 * N(1, 1) + 2 * N(1, 2) + N(2, 0) + 2 * N(2, 1) + N(2, 2)) >> 4;
      const level = lv[Math.min(gr - 1, y >> 4) * gc + Math.min(gc - 1, x >> 4)];
      let gv = (g * (strength * level)) >> 10;
      const i = (y * w + x) * ch;
      const lum = ch === 3 ? (cur[i] + 2 * cur[i + 1] + cur[i + 2]) >> 2 : cur[i];
      if (lum < 38) gv = 0;
      for (let k = 0; k < ch; k++) out[i + k] = clamp255(cur[i + k] + gv);
    }
    return out;
  }

  // ------------------------------------------------------------------ teacher (bh_teacher_np.IntNet)
  function loadModel(bytes) {
    const id = sha256hex(bytes);
    let p = 8, layers = [], head = null;
    while (p + 12 <= bytes.length) {
      const n = u32(bytes, p), kind = String.fromCharCode(bytes[p + 4], bytes[p + 5], bytes[p + 6], bytes[p + 7]);
      if (crc32(bytes, p + 4, p + 8 + n) !== u32(bytes, p + 8 + n)) throw new Error("teacher model file damaged");
      const q = p + 8;
      if (kind === "HEAD") head = { planes: bytes[q + 1], qchan: bytes[q + 2], n: bytes[q + 3] };
      else if (kind === "LAYR") {
        const cin = u16(bytes, q), cout = u16(bytes, q + 2), relu = bytes[q + 4], shift = bytes[q + 5];
        const nw = cout * 9 * cin, W = new Float64Array(nw);
        for (let i = 0; i < nw; i++) { const b = bytes[q + 6 + i]; W[i] = b > 127 ? b - 256 : b; }
        const Bs = new Float64Array(cout);
        for (let i = 0; i < cout; i++) { const v = u32(bytes, q + 6 + nw + 4 * i); Bs[i] = v > 2147483647 ? v - 4294967296 : v; }
        layers.push({ cin, cout, relu, shift, W, B: Bs });
      } else if (kind === "END ") break;
      p += 12 + n;
    }
    return { id, head, layers };
  }
  function teacherApply(net, img, h, w, C, qv) {
    const L = net.layers.length, cin0 = C + (net.head.qchan ? 1 : 0), out = new Uint8Array(img.length), band = 64;
    for (let y0 = 0; y0 < h; y0 += band) {
      const y1 = Math.min(h, y0 + band), a0 = Math.max(0, y0 - L), a1 = Math.min(h, y1 + L), H = a1 - a0;
      let a = new Float64Array(H * w * cin0), ca = cin0;
      for (let y = 0; y < H; y++) for (let x = 0; x < w; x++) {
        const o = (y * w + x) * cin0, s = ((a0 + y) * w + x) * C;
        for (let k = 0; k < C; k++) a[o + k] = img[s + k] - 128;
        if (net.head.qchan) a[o + C] = qv - 128;
      }
      for (const ly of net.layers) {
        const nx = new Float64Array(H * w * ly.cout), half = ly.shift > 0 ? Math.pow(2, ly.shift - 1) : 0, div = Math.pow(2, ly.shift);
        for (let y = 0; y < H; y++) for (let x = 0; x < w; x++) {
          for (let co = 0; co < ly.cout; co++) {
            let acc = ly.B[co];
            for (let ky = 0; ky < 3; ky++) {
              const yy = Math.min(H - 1, Math.max(0, y + ky - 1));
              for (let kx = 0; kx < 3; kx++) {
                const xx = Math.min(w - 1, Math.max(0, x + kx - 1)), ai = (yy * w + xx) * ca, wi = ((co * 3 + ky) * 3 + kx) * ly.cin;
                for (let c = 0; c < ly.cin; c++) acc += ly.W[wi + c] * a[ai + c];
              }
            }
            let v = ly.shift > 0 ? Math.floor((acc + half) / div) : acc;
            v = ly.relu ? (v < 0 ? 0 : v > 255 ? 255 : v) : (v < -255 ? -255 : v > 255 ? 255 : v);
            nx[(y * w + x) * ly.cout + co] = v;
          }
        }
        a = nx; ca = ly.cout;
      }
      for (let y = y0; y < y1; y++) for (let x = 0; x < w; x++) for (let k = 0; k < C; k++) {
        const i = (y * w + x) * C + k; out[i] = clamp255(img[i] + a[((y - a0) * w + x) * ca + k]);
      }
    }
    return out;
  }

  // ------------------------------------------------------------------ v1 files (old pixel coder)
  function decodeV1(buf, off, len, w, h, ch, X, bond) {
    const PB = 11, PM = 1 << PB, NACT = 8, NK1 = 12;
    const d = { b: buf, p: off, end: off + len, range: 0xFFFFFFFF, code: 0 };
    const get = () => d.p < d.end ? d.b[d.p++] : 0;
    for (let i = 0; i < 5; i++) d.code = (d.code * 256 + get()) % 4294967296;
    const bit = (P, i) => {
      const bound = (d.range >>> PB) * P[i]; let b;
      if (d.code < bound) { d.range = bound; P[i] += (PM - P[i]) >> 5; b = 0; } else { d.code -= bound; d.range -= bound; P[i] -= P[i] >> 5; b = 1; }
      while (d.range < 16777216) { d.range *= 256; d.code = d.code * 256 + get(); }
      return b;
    };
    const un = new Uint16Array(3 * NACT * (NK1 + 1)).fill(PM / 2), ma = new Uint16Array(3 * NK1 * NK1).fill(PM / 2), sgn = new Uint16Array(3 * NACT).fill(PM / 2);
    const lim = [0, 2, 5, 9, 16, 30, 60], act = a => { for (let i = 0; i < 7; i++) if (a <= lim[i]) return i; return 7; };
    const step = 2 * X + 1, rec = new Uint8Array(w * h * ch), order = [1, 0, 2];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let gm = 0;
      for (let oi = 0; oi < ch; oi++) {
        const k = ch === 3 ? order[oi] : 0, cm = ch === 3 ? oi : 0, P = (xx, yy) => rec[(yy * w + xx) * ch + k];
        let A, B, C, D;
        if (y === 0) { A = B = C = D = x ? P(x - 1, 0) : 128; }
        else { const b = P(x, y - 1); A = x ? P(x - 1, y) : b; B = b; C = x ? P(x - 1, y - 1) : b; D = x + 1 < w ? P(x + 1, y - 1) : b; }
        let pred = med3(A, B, C); const m0 = pred;
        if (bond && ch === 3 && oi > 0) pred = clamp255(pred + gm);
        const ac = act(Math.abs(D - B) + Math.abs(B - C) + Math.abs(C - A));
        let kk = 0; while (kk < 30 && bit(un, (cm * NACT + ac) * (NK1 + 1) + (kk < NK1 ? kk : NK1))) kk++;
        let v = 1; for (let i = kk - 1; i >= 0; i--) v = v * 2 + bit(ma, (cm * NK1 + (kk < NK1 ? kk : NK1 - 1)) * NK1 + (i < NK1 ? i : NK1 - 1));
        let u = v - 1; if (u && bit(sgn, cm * NACT + ac)) u = -u;
        const r = clamp255(pred + u * step); rec[(y * w + x) * ch + k] = r;
        if (oi === 0) gm = r - m0;
      }
    }
    return rec;
  }

  // ------------------------------------------------------------------ file
  function decode(file, models) {
    const b = file instanceof Uint8Array ? file : new Uint8Array(file);
    const SIG = [0x89, 0x42, 0x48, 0x49, 0x0D, 0x0A, 0x1A, 0x0A];
    for (let i = 0; i < 8; i++) if (b[i] !== SIG[i]) throw new Error("not a .bhi file");
    let p = 8, complete = false; const ch = {}, strips = {}, lvls = {}; let headLen = 0;
    while (p + 12 <= b.length) {
      const n = u32(b, p), kind = String.fromCharCode(b[p + 4], b[p + 5], b[p + 6], b[p + 7]);
      if (p + 12 + n > b.length) break;
      const ok = crc32(b, p + 4, p + 8 + n) === u32(b, p + 8 + n);
      if (kind === "STRP") { if (ok && n >= 2) strips[u16(b, p + 8)] = { buf: b, off: p + 10, len: n - 2 }; }
      else if (kind === "BLVL") { if (ok && n >= 1) lvls[b[p + 8]] = { buf: b, off: p + 9, len: n - 1 }; }
      else if (kind === "BBND") { if (ok) ch.BBND = { off: p + 8, len: n }; }   // optional: damage only loosens bounds
      else {
        if (!ok) throw new Error(`chunk ${kind.trim()} failed its check: refusing the file (never wrong)`);
        ch[kind] = { off: p + 8, len: n };
        if (kind === "HEAD") headLen = n;
      }
      p += 12 + n;
      if (kind === "END " && ok) { complete = true; break; }
    }
    if (!ch.HEAD) throw new Error("missing HEAD chunk");
    const txt = k => ch[k] ? new TextDecoder().decode(b.subarray(ch[k].off, ch[k].off + ch[k].len)) : "";
    const H = ch.HEAD.off, w = u32(b, H), h = u32(b, H + 4), C = b[H + 8];
    let rec, known, fixed = null, info = { version: 2 };
    if (headLen === 13) {                    // version 1
      const X = b[H + 10], bond = b[H + 11];
      rec = decodeV1(b, ch.DATA.off, ch.DATA.len, w, h, C, X, bond); known = new Uint8Array(w * h).fill(1);
      info = { version: 1, X };
    } else {
      const X = b[H + 10], fl = u16(b, H + 11), srows = u16(b, H + 13), baseKind = b[H + 15], extras = b[H + 16];
      const ver = b[H + 9];
      if (ver !== 2 && ver !== 3) throw new Error(`unknown .bhi version ${ver}: refusing (never wrong)`);
      info.version = ver;
      if (baseKind > 2 || (fl >> 11)) throw new Error("this file uses a newer BH feature than this viewer knows: refusing (never wrong)");
      let cur = null;
      // bound maps (worst pixel per 32x32 area): key k = level chunks received, 255 = whole base without fix-ups
      const bmaps = {};
      if (ch.BBND) {
        let q = ch.BBND.off; const e = ch.BBND.off + ch.BBND.len;
        while (q + 9 <= e) {
          const k = b[q], r = u16(b, q + 1), c = u16(b, q + 3), nn = u32(b, q + 5);
          bmaps[k] = { rows: r, cols: c, v: intsDecode(b, q + 9, nn, r * c, c) };
          q += 9 + nn;
        }
      }
      if (baseKind === 1 && (extras & 4)) {
        if (!ch.BASP) throw new Error("missing BASP chunk");
        const q = ch.BASP.off, levels = b[q], rho = b[q + 1] > 127 ? b[q + 1] - 256 : b[q + 1], ns = b[q + 3];
        const steps = []; for (let i = 0; i < ns; i++) steps.push(u16(b, q + 4 + 2 * i));
        const ng = b[q + 4 + 2 * ns], whole = Array.from(b.subarray(q + 5 + 2 * ns, q + 5 + 2 * ns + ng - 1));
        let ngood = 0; while (ngood < ng && lvls[ngood]) ngood++;
        if (ngood === 0) throw new Error("the coarsest level (LL) of the base is lost: nothing true to show, refusing (never wrong)");
        const groups = []; for (let g = 0; g < ngood; g++) groups.push(lvls[g]);
        cur = waveletDecodeSplit(groups, ngood, w, h, C, levels, steps, rho);
        if (ngood < ng) {
          const bound = whole[ngood - 1], tiles = bmaps[ngood] || null;
          known = new Uint8Array(w * h).fill(2); rec = cur;
          Object.assign(info, { X: X === 255 ? null : X, base: "wavelet", partial: true, levelsReceived: ngood, levelsTotal: ng,
            bound, boundTiles: tiles, status: `PARTIAL: ${ng - ngood} of ${ng} base levels lost - blurry but true: every pixel within ${bound}/255` +
              (tiles ? " (tighter per area)" : "") });
        }
      } else if (baseKind === 2) {
        if (!ch.BLKS) throw new Error("missing BLKS chunk");
        cur = blocksDecode(b, ch.BLKS.off, ch.BLKS.len, w, h, C);
      } else if (baseKind === 1) {
        const q = ch.BASE.off, levels = b[q], rho = b[q + 1] > 127 ? b[q + 1] - 256 : b[q + 1], ns = b[q + 3];
        const steps = []; for (let i = 0; i < ns; i++) steps.push(u16(b, q + 4 + 2 * i));
        cur = waveletDecode(b, q + 4 + 2 * ns, ch.BASE.len - 4 - 2 * ns, w, h, C, levels, steps, rho);
      }
      if (baseKind === 1 && !info.partial) {
        const bq = (extras & 4) ? ch.BASP.off : ch.BASE.off, qv = b[bq + 2];
        if (extras & 1) {
          const want = Array.from(b.subarray(ch.TCHR.off, ch.TCHR.off + 32), v => v.toString(16).padStart(2, "0")).join("");
          const m = (models || []).find(mm => mm.id === want);
          if (!m) throw new Error(`this picture needs teacher model ${want.slice(0, 16)}... - drop the .bhm file in too (refusing rather than showing a wrong picture)`);
          cur = teacherApply(m.net || (m.net = loadModel(m.bytes)), cur, h, w, C, qv);
        }
        if (extras & 2) {
          const g = ch.GRAN.off, gs = b[g], seed = u32(b, g + 1), gr = u16(b, g + 5), gc = u16(b, g + 7);
          const lv = intsDecode(b, g + 9, ch.GRAN.len - 9, gr * gc, gc);
          cur = grainApply(cur, w, h, C, lv, gr, gc, gs, seed);
        }
      }
      if (info.partial) { /* already set: base levels lost */ }
      else if (X === 255) { rec = cur; known = new Uint8Array(w * h).fill(1); }
      else {
        const nstrip = (srows === 0 || srows >= h) ? 1 : Math.ceil(h / srows), lst = [];
        for (let i = 0; i < nstrip; i++) lst.push(strips[i] || null);
        const r = pixelDecode(lst, w, h, C, X, fl, srows, cur, null);
        rec = r.rec; known = r.known;
        info.lost = lst.map((s, i) => s ? -1 : i).filter(i => i >= 0);
        if (info.lost.length && cur && bmaps[255]) {   // lost strip: show the base there, with its measured bound
          const tm = bmaps[255], sr = (srows > 0 && srows < h) ? srows : h; let worst = 0;
          for (let i = 0; i < w * h; i++) if (!known[i]) known[i] = 2;
          for (const st of info.lost) for (let y = st * sr; y < Math.min(h, (st + 1) * sr); y += 1) {
            const ty = (y / 32) | 0; for (let tx = 0; tx < tm.cols; tx++) worst = Math.max(worst, tm.v[ty * tm.cols + tx]);
          }
          Object.assign(info, { bound: worst, boundTiles: tm, status: `strips ${info.lost.join(", ")} lost: shown from the base, within ${worst}/255 there (rest within ${X})` });
        }
      }
      if (cur && !info.partial) { fixed = new Uint8Array(w * h); for (let i = 0; i < w * h; i++) for (let k = 0; k < C; k++) if (rec[i * C + k] !== cur[i * C + k]) fixed[i] = 1; }
      Object.assign(info, { X: X === 255 ? null : X, base: ["none", "wavelet", "blocks"][baseKind], teacher: !!(extras & 1), grain: !!(extras & 2), strips: Object.keys(strips).length, levelsSplit: !!(extras & 4), match: (fl & (F_MATCH | F_MATCH0 | F_MATCHPX)) !== 0 });
    }
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const o = 4 * i;
      if (known[i] === 0) { const x = i % w, y = (i / w) | 0, v = (((x >> 3) + (y >> 3)) & 1) ? 144 : 112; rgba[o] = rgba[o + 1] = rgba[o + 2] = v; }
      else if (C === 3) { rgba[o] = rec[3 * i]; rgba[o + 1] = rec[3 * i + 1]; rgba[o + 2] = rec[3 * i + 2]; }
      else { rgba[o] = rgba[o + 1] = rgba[o + 2] = rec[i]; }
      rgba[o + 3] = 255;
    }
    return { width: w, height: h, channels: C, rec, rgba, known, fixed, promise: txt("PROM"), look: txt("LOOK"), meta: txt("META"), complete, info };
  }


  // ------------------------------------------------------------------ .bhv video (native BH only), same maths as bhv.py
  function mcPlane(ref, w, h, bs, mvx, mvy) {
    const out = new Uint8Array(w * h), nbx = Math.ceil(w / bs);     // as bh_mc in bhcore.c
    const P = (x, y) => ref[Math.min(Math.max(y, 0), h - 1) * w + Math.min(Math.max(x, 0), w - 1)];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const b = ((y / bs) | 0) * nbx + ((x / bs) | 0);
      const X2 = 2 * x + mvx[b], Y2 = 2 * y + mvy[b];
      const xx = X2 >> 1, yy = Y2 >> 1, fx = X2 & 1, fy = Y2 & 1;
      let v;
      if (!fx && !fy) v = P(xx, yy);
      else if (fx && !fy) v = (P(xx, yy) + P(xx + 1, yy) + 1) >> 1;
      else if (!fx && fy) v = (P(xx, yy) + P(xx, yy + 1) + 1) >> 1;
      else v = (P(xx, yy) + P(xx + 1, yy) + P(xx, yy + 1) + P(xx + 1, yy + 1) + 2) >> 2;
      out[y * w + x] = v;
    }
    return out;
  }
  function yuvToRgba(Y, U, V, w, h) {      // BT.601 limited range, integer (as bhv.yuv_to_rgb), only for looking
    const out = new Uint8ClampedArray(w * h * 4), cw = w >> 1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x, c = (y >> 1) * cw + (x >> 1), C = (Y[i] - 16) * 298, u = U[c] - 128, v = V[c] - 128;
      out[4 * i] = (C + 409 * v + 128) >> 8; out[4 * i + 1] = (C - 100 * u - 208 * v + 128) >> 8;
      out[4 * i + 2] = (C + 516 * u + 128) >> 8; out[4 * i + 3] = 255;
    }
    return out;
  }
  function decodeBHV(file) {
    const b = file instanceof Uint8Array ? file : new Uint8Array(file);
    const SIG = [0x89, 0x42, 0x48, 0x56, 0x0D, 0x0A, 0x1A, 0x0A];
    for (let i = 0; i < 8; i++) if (b[i] !== SIG[i]) throw new Error("not a .bhv file");
    let p = 8; const hd = {}, fr = {};
    while (p + 12 <= b.length) {
      const n = u32(b, p), kind = String.fromCharCode(b[p + 4], b[p + 5], b[p + 6], b[p + 7]);
      if (p + 12 + n > b.length) break;
      const ok = crc32(b, p + 4, p + 8 + n) === u32(b, p + 8 + n);
      if (kind === "FRAM" || kind === "FRM2") { if (ok) fr[u32(b, p + 8)] = p + 8; }
      else { if (!ok) throw new Error(`chunk ${kind.trim()} failed its check: refusing the file (never wrong)`); hd[kind] = { off: p + 8, len: n }; }
      p += 12 + n;
      if (kind === "END ") break;
    }
    if (!hd.HEAD) throw new Error("missing HEAD chunk");
    const H = hd.HEAD.off, w = u32(b, H), h = u32(b, H + 4), nf = u32(b, H + 8), fn = u16(b, H + 12), fd = u16(b, H + 14);
    const X = b[H + 17], baseKind = b[H + 18], keyint = u16(b, H + 20);
    if (baseKind) throw new Error("this .bhv has an H.264/AV1 base: the browser plays native BH video only (use bhv.py decode)");
    const shapes = [[w, h], [w >> 1, h >> 1], [w >> 1, h >> 1]], BS = 16, nbx = Math.ceil(w / BS), nby = Math.ceil(h / BS);
    const frames = [], known = [], yuv = [];
    let prev = null, prevBase = null;
    const rd = (q, steps) => { const st = []; for (let i = 0; i < 16; i++) st.push(u16(b, q + 2 * i)); return st; };
    for (let fi = 0; fi < nf; fi++) {
      const q0 = fr[fi];
      if (q0 === undefined || (prev === null && fi % keyint !== 0)) {
        const g = shapes.map(([pw, ph]) => new Uint8Array(pw * ph).fill(128));
        yuv.push(g); known.push(false); prev = null; prevBase = null; continue;
      }
      let q = q0 + 5; const kind = b[q0 + 4], rec = [], baseUsed = [];
      if (kind === 0) {
        for (let k = 0; k < 3; k++) {
          const [pw, ph] = shapes[k], nw = u32(b, q); q += 4; const steps = rd(q); q += 32;
          const wrec = nw ? waveletDecode(b, q, nw, pw, ph, 1, 5, steps, 0) : null; q += nw;
          const fl = u16(b, q), n = u32(b, q + 2); q += 6;
          const r = pixelDecode([{ buf: b, off: q, len: n }], pw, ph, 1, X, fl, 0, wrec, null); q += n;
          rec.push(r.rec); baseUsed.push(wrec || r.rec);
        }
      } else {
        const n1 = u32(b, q), n2 = u32(b, q + 4); q += 8;
        const mvx = intsDecode(b, q, n1, nbx * nby, nbx); q += n1;
        const mvy = intsDecode(b, q, n2, nbx * nby, nbx); q += n2;
        const cx = mvx.map(v => (v + 1) >> 1), cy = mvy.map(v => (v + 1) >> 1);
        for (let k = 0; k < 3; k++) {
          const [pw, ph] = shapes[k];
          let base = k ? mcPlane(prev[k], pw, ph, BS >> 1, cx, cy) : mcPlane(prev[k], pw, ph, BS, mvx, mvy);
          if (kind === 2) {            // + the small wavelet picture of what changed
            const nw = u32(b, q); q += 4; const steps = rd(q); q += 32;
            const wrec = waveletDecode(b, q, nw, pw, ph, 1, 5, steps, 0); q += nw;
            for (let i = 0; i < base.length; i++) base[i] = clamp255(base[i] + 2 * (wrec[i] - 128));
          }
          const fl = u16(b, q), n = u32(b, q + 2); q += 6;
          let hint = null;
          if (prevBase) { hint = new Uint8Array(pw * ph); for (let i = 0; i < hint.length; i++) hint[i] = prev[k][i] !== prevBase[k][i] ? 1 : 0; }
          const r = pixelDecode([{ buf: b, off: q, len: n }], pw, ph, 1, X, fl, 0, base, hint); q += n;
          rec.push(r.rec); baseUsed.push(base);
        }
      }
      yuv.push(rec); known.push(true); prev = rec; prevBase = baseUsed;
    }
    for (const f of yuv) frames.push(yuvToRgba(f[0], f[1], f[2], w, h));
    const txt = k => hd[k] ? new TextDecoder().decode(b.subarray(hd[k].off, hd[k].off + hd[k].len)) : "";
    return { width: w, height: h, frames, yuv, known, fps: [fn, fd], X, keyint, promise: txt("PROM"),
      lost: known.map((k, i) => k ? -1 : i).filter(i => i >= 0) };
  }

  const BHI = { decode, decodeBHV, sha256hex, loadModel };
  if (typeof module !== "undefined" && module.exports) module.exports = BHI; else root.BHI = BHI;
})(typeof window !== "undefined" ? window : this);
