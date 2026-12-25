#!/usr/bin/env python3
"""
dm_test.py - DARK MATTER: talk only when the shared guess is wrong (rebuilt Oct 19, 2026).

Idea (Shio): the receiver already knows things without being told (a guess, a rule, the last value).
Silence can mean "the guess was right". Catch: silence looks exactly like a lost packet, so every packet
carries a counter, a "still here" heartbeat goes out after H silent seconds, and until a second is
confirmed the screen shows a GUARANTEED RANGE, never a bare number.

Data: SKAB, a real water-pump rig (github.com/waico/SKAB): 8 sensors read once a second, all 35
recordings = 46,806 seconds. 10% of packets are lost on purpose (each packet, each direction).

Promise X = k x each sensor's own second-to-second noise (measured on the fault-free recording).
Fastest change (vmax) = the largest second-to-second jump of each sensor in ALL the data
(a real device would use its datasheet / physics).

Packet: 1 B kind + 2 B counter + body + 2 B CRC. Body = BHO update: (skip, change) pairs in 5-bit
slots, three per 2-byte node. Shown value = guess + q * step, so every shown value is within X.

Ways:
  A  every second, guess = last shown value
  B  every second, smart guess (VAR: least squares on the last 3 shown seconds, learned only from
     the fault-free recording, so both sides can compute it for free)
  C  only on surprise, guess = last shown         (silence = "the guess is still right")
  D  only on surprise, smart guess                (the original "dark matter")
  E  industry send-on-change: send a sensor when it moved more than X since last sent,
     2 B header + (1 B id + 2 B value) per sensor + 2 B CRC, no counter, no resend, no range:
     the screen just shows the last value heard.
Upgrades tested (Oct 19):
  +center  when a sensor must be updated, send the CENTER of its noise (a running average) instead of
           the noisy reading, nudged so it is still within X of the real reading (the trick that made
           noisy screen video 10x cheaper, notes section 46)
  H        heartbeat after H silent seconds (10 = original, also 3)

Scoring, per second (all 8 sensors together):
  guaranteed  the receiver has confirmed this very second: it shows a number it KNOWS is within X
  range       otherwise: last confirmed value +- X +- vmax x seconds since, plus a yellow 'probably' guess
  wrong       a number or range on screen that did not contain the truth (must be 0 for BH ways)
Run: python3 -I dm_test.py <path to SKAB/data> [out_dir]
"""
import os
import sys

import numpy as np
import pandas as pd

LOSS, W, OVER = 0.10, 3, 5            # loss rate, VAR window, packet overhead bytes (kind+counter+CRC)


def read(path):
    df = pd.read_csv(path, sep=";", index_col="datetime")
    return df[[c for c in df.columns if c not in ("anomaly", "changepoint")]].to_numpy(float)


def load(root):
    free, recs = None, []
    for d, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            if f.endswith(".csv"):
                v = read(os.path.join(d, f))
                recs.append(v)
                if "anomaly-free" in d:
                    free = v
    return free, recs


def ue_len(v):
    return 1 if v < 31 else 1 + 1 + (max(v - 31, 1).bit_length() - 1) // 4


zz = lambda v: 2 * v if v >= 0 else -2 * v - 1


def body_bytes(q):
    n, idx = 0, 0
    for c, v in enumerate(q):
        if v:
            n += ue_len(c - idx) + ue_len(zz(int(v)))
            idx = c + 1
    n += ue_len(len(q) - idx)
    return 2 * -(-n // 3)


def features(hist, noise):
    return ((hist[:-1] - hist[-1]) / noise).ravel()


def train_var(free, noise):
    Xs = np.stack([features(free[i - W:i], noise) for i in range(W, len(free))])
    Ys = np.stack([(free[i] - free[i - 1]) / noise for i in range(W, len(free))])
    coef, *_ = np.linalg.lstsq(np.c_[Xs, np.ones(len(Xs))], Ys, rcond=None)
    return coef


class Guesser:
    def __init__(self, kind, noise, coef):
        self.kind, self.noise, self.coef = kind, noise, coef

    def __call__(self, hist):
        if self.kind == "hold" or len(hist) < W:
            return hist[-1]
        h = np.array(hist[-W:])
        return h[-1] + self.noise * (np.r_[features(h, self.noise), 1] @ self.coef)


def sim_bh(vals, guess, X, vmax, every, H, center, rng, trace=None):
    """One recording, one BH way. Returns a dict of counts."""
    T, S = len(vals), [vals[0].copy()]                 # S = what the receiver shows (keyframe first, delivered)
    out = dict(sec=T - 1, sent=0, bytes=0, resend=0, rbytes=0, guar=0, wrong=0, yellow_ok=0, nonguar=0,
               width=0.0, final_bad=0, trig=np.zeros(len(X)))
    ema = vals[0].copy()
    step = X if center else 2 * X
    pk = {}                                            # counter -> (time sent, bytes)
    arrived, nxt, ctr = set(), 0, 0                    # receiver: arrived counters, next expected counter
    conf_t, last_send, last_arrival = 0, 0, 0
    want = {}                                          # counter -> time the resend lands
    for t in range(1, T):
        v = vals[t]
        ema = np.where(np.abs(v - ema) > 4 * X, v, 0.9 * ema + 0.1 * v)
        g = guess(S)
        broke = np.abs(v - g) > X
        send = every or broke.any() or (t - last_send >= H)
        if send:
            q = np.zeros(len(v))
            if broke.any():
                tgt = np.clip(ema, v - X / 2, v + X / 2) if center else v
                q[broke] = np.rint((tgt[broke] - g[broke]) / step[broke])
            if every:                                  # every-second ways update every sensor that drifted
                tgt = np.clip(ema, v - X / 2, v + X / 2) if center else v
                q = np.rint((tgt - g) / step)
            shown = g + q * step
            assert np.all(np.abs(shown - v) <= X * (1 + 1e-9))
            out["trig"] += broke
            b = OVER + body_bytes(q)
            pk[ctr] = (t, b)
            out["sent"] += 1
            out["bytes"] += b
            if rng.random() >= LOSS:
                arrived.add(ctr)
                last_arrival = t
            ctr += 1
            last_send = t
        else:
            shown = g
        S.append(shown)
        # resends: each try = the receiver asks + the sender resends; both can be lost
        for c in [c for c, when in want.items() if when == t]:
            out["resend"] += 1
            out["rbytes"] += pk[c][1]
            if rng.random() >= LOSS and rng.random() >= LOSS:
                del want[c]
                arrived.add(c)
            else:
                want[c] = t + 1
        # receiver: anything missing it can see? (a later counter arrived, or the heartbeat is overdue)
        top = max(arrived) if arrived else -1
        missing = [c for c in range(nxt, top) if c not in arrived]
        if t - last_arrival > H + 1:
            missing = [c for c in range(nxt, ctr) if c not in arrived]
        for c in missing:
            want.setdefault(c, t + 1)
        while nxt in arrived:
            nxt += 1
        # confirmed up to: time of the newest packet in the unbroken chain (silence before it is proven)
        if nxt > 0:
            conf_t = max(conf_t, pk[nxt - 1][0])
        if every and nxt == ctr:
            conf_t = t
        if conf_t == t:
            out["guar"] += 1
            if np.any(np.abs(S[t] - v) > X * (1 + 1e-9)):
                out["wrong"] += 1
            if trace is not None:
                trace.append((t, S[t].copy(), S[t] - X, S[t] + X, None, send))
        else:
            age = t - conf_t
            lo, hi = S[conf_t] - X - vmax * age, S[conf_t] + X + vmax * age
            out["nonguar"] += 1
            out["width"] += float(np.mean((hi - lo) / (2 * X)))
            if np.any((v < lo - 1e-9) | (v > hi + 1e-9)):
                out["wrong"] += 1
            chain = list(S[:conf_t + 1])               # receiver's 'probably': keep guessing from what it confirmed
            for _ in range(age):
                chain.append(guess(chain))
            if np.all(np.abs(chain[-1] - v) <= X * (1 + 1e-9)):
                out["yellow_ok"] += 1
            if trace is not None:
                trace.append((t, S[t].copy(), lo, hi, S[t].copy(), send))
    out["final_bad"] = int(sum(np.any(np.abs(S[t] - vals[t]) > X * (1 + 1e-9)) for t in range(T)))
    return out


def sim_industry(vals, X, rng):
    T = len(vals)
    sent_val, shown = vals[0].copy(), vals[0].copy()
    out = dict(sec=T - 1, sent=0, bytes=0, wrong=0)
    for t in range(1, T):
        v = vals[t]
        ch = np.abs(v - sent_val) > X
        if ch.any():
            sent_val = np.where(ch, v, sent_val)
            out["sent"] += 1
            out["bytes"] += 2 + 3 * int(ch.sum()) + 2
            if rng.random() >= LOSS:
                shown = np.where(ch, v, shown)
        if np.any(np.abs(shown - v) > X * (1 + 1e-9)):
            out["wrong"] += 1
    return out


def total(rs):
    t = {k: 0 for k in rs[0] if k != "trig"}
    t["trig"] = 0
    for r in rs:
        for k in r:
            t[k] = t[k] + r[k]
    return t


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "SKAB/data"
    outdir = sys.argv[2] if len(sys.argv) > 2 else "."
    free, recs = load(root)
    allv = np.concatenate(recs)
    noise = np.diff(free, axis=0).std(0) / np.sqrt(2) + 1e-9
    vmax = np.max(np.concatenate([np.abs(np.diff(r, axis=0)) for r in recs]), axis=0)
    coef = train_var(free, noise)
    names = ["Accel1", "Accel2", "Current", "Pressure", "Temp", "Thermocouple", "Voltage", "Flow"]
    secs = sum(len(r) - 1 for r in recs)
    lines = [f"DARK MATTER rebuild: {len(recs)} recordings, {secs + len(recs):,} seconds, 8 sensors, "
             f"{int(LOSS * 100)}% of packets lost.",
             "Fastest change (vmax, in noise units): " +
             ", ".join(f"{n} {m:.0f}" for n, m in zip(names, vmax / noise)), ""]
    ways = [("A. every second, guess = last value", "hold", True, 10, False),
            ("B. every second, smart guess", "var", True, 10, False),
            ("C. only on surprise, guess = last value", "hold", False, 10, False),
            ("D. only on surprise, smart guess (original dark matter)", "var", False, 10, False),
            ("D+center (send the noise center)", "var", False, 10, True),
            ("C+center (hold + noise center)", "hold", False, 10, True),
            ("C+center, heartbeat 3 s", "hold", False, 3, True),
            ("D+center, heartbeat 3 s", "var", False, 3, True)]
    summary = {}
    for k in (1, 3):
        X = noise * k
        lines.append(f"=== Promise X = {k} x each sensor's noise ===")
        lines.append(f"{'way':<56}{'pkts/hr':>9}{'bytes/hr':>10}{'guaranteed':>11}{'wrong':>7}"
                     f"{'range width':>12}{'record ok':>10}")
        for name, gk, every, H, center in ways:
            g = Guesser(gk, noise, coef)
            rs = [sim_bh(r, g, X, vmax, every, H, center, np.random.default_rng(i)) for i, r in enumerate(recs)]
            T = total(rs)
            ph = 3600 / T["sec"]
            wid = T["width"] / max(T["nonguar"], 1)
            ok = "yes" if T["final_bad"] == 0 else f"NO {T['final_bad']}"
            lines.append(f"{name:<56}{(T['sent'] + T['resend']) * ph:>9,.0f}{(T['bytes'] + T['rbytes']) * ph:>10,.0f}"
                         f"{100 * T['guar'] / T['sec']:>10.1f}%{T['wrong']:>7}{wid:>11.1f}x{ok:>10}")
            summary[(k, name)] = T
        rs = [sim_industry(r, X, np.random.default_rng(i)) for i, r in enumerate(recs)]
        T = total(rs)
        ph = 3600 / T["sec"]
        lines.append(f"{'E. industry send-on-change, no BH safety':<56}{T['sent'] * ph:>9,.0f}{T['bytes'] * ph:>10,.0f}"
                     f"{'(always)':>11}{T['wrong']:>7}   = {100 * T['wrong'] / T['sec']:.1f}% of seconds wrong")
        Td = summary[(k, ways[3][0])]
        lines.append("Which sensors made D speak (share of seconds each one broke the promise): " +
                     ", ".join(f"{n} {100 * c / T['sec']:.1f}%" for n, c in zip(names, Td["trig"])))
        lines.append("Range after 1 silent second, per sensor (1 + vmax/X, in units of 2X): " +
                     ", ".join(f"{n} {1 + m / k:.1f}x" for n, m in zip(names, vmax / noise)))
        lines.append("")
    lines += ["guaranteed = seconds the receiver KNOWS every reading is within X right now.",
              "range width = average width of the guaranteed range on unconfirmed seconds, in units of 2X "
              "(1.0x = as tight as a confirmed number).",
              "record ok = after resends, every second of the final record is within X (exact record).",
              "pkts/bytes per hour include resends. Bytes: 5 B header/counter/CRC + BH node body."]
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(outdir, "dm_results_v2.txt"), "w") as f:
        f.write(txt + "\n")
    plot(recs, noise, vmax, coef, outdir, names)


def plot(recs, noise, vmax, coef, outdir, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = recs[0]                                        # the fault-free recording (normal running)
    s, k, X = 2, 3, noise * 3                          # sensor 2 = motor current, X = 3 noise
    seg = slice(500, 650)
    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, (title, gk, every, H, center) in zip(axs, [
            ("A: sends every second", "hold", True, 10, False),
            ("D+center: speaks only when the guess breaks the promise", "var", False, 10, True)]):
        tr = []
        sim_bh(r, Guesser(gk, noise, coef), X, vmax, every, H, center, np.random.default_rng(7), trace=tr)
        tr = [x for x in tr if seg.start <= x[0] < seg.stop]
        t = np.array([x[0] for x in tr])
        truth = r[t, s] / noise[s]
        shown = np.array([x[1][s] for x in tr]) / noise[s]
        lo = np.array([x[2][s] for x in tr]) / noise[s]
        hi = np.array([x[3][s] for x in tr]) / noise[s]
        sent = np.array([x[5] for x in tr])
        ax.fill_between(t, lo, hi, color="#2a9d8f", alpha=0.18, step="mid", label="what the screen guarantees")
        ax.plot(t, truth, color="black", lw=1, label="true reading")
        ax.step(t, shown, where="mid", color="#1d6fb8", lw=2, label="shown value (always within X of the truth)")
        ax.scatter(t[sent], truth[sent], color="#e76f51", s=14, zorder=3, label="a packet was sent (any of the 8 sensors)")
        ax.set_title(f"{title}  ({int(sent.sum())} packets in {len(t)} s)")
        ax.set_ylabel(f"{names[s]} (noise units)")
        ax.legend(loc="upper right", fontsize=8)
    axs[1].set_xlabel("second")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "dm_trace_v2.png"), dpi=110)


if __name__ == "__main__":
    main()
