#!/usr/bin/env python3
"""
bh_swarm_range_test.py - swarm drones share READINGS, each answer carries its promise (a range).

Same kind of swarm as bh_swarm_test.py, 1 hour, 5 x 5 km cut into 25 zones of 1 km. Each zone has a
real oxygen level that drifts slowly (at most 0.001 % per second). Every drone measures the zone it
is in every 10 s. An honest drone's reading is within 0.05 % of the truth, so it can promise
"within X = 0.1 %"; an older reading promises a wider range (X + 0.001 % per second of age).

Trouble on purpose: 4 commuters have BROKEN sensors (read 0.3-0.6 % too high, and don't know it);
3 commuters are HACKED (they have real keys, so their seals pass, and they answer every question
with a fake value 0.8 % too high).

Commuters ask about a random zone every 30 s: WANT + zone. Up to 3 nearby drones that know it reply
HAVE + zone + range + age (three answers, like BH's triple rule). The asker then does one of:
  first answer   believes the first reply (no checking)
  overlap        the truth must be in every honest range, so it shows the OVERLAP of the replies. If the
                 ranges don't overlap, someone is broken or lying: it shows "unknown" and calls a board
                 meeting (asks again for up to 20 s), then believes only the biggest group of replies that
                 agree, if there is one, and reports the odd ones out.
  2 witnesses    overlap, but never shows an answer backed by only ONE drone: waits (up to 2 min) for a
                 second drone whose range agrees, else "unknown"
  + mechanics    same, plus 4 mechanic drones (tier 4). A drone reported twice gets visited when a mechanic
                 passes within range: broken sensor -> recalibrated; hacked -> banned (its ID goes on a
                 ban list that reaches everyone 60 s later, and its replies are ignored).
WRONG = the shown range does not contain the real value.
Run: python3 bh_swarm_range_test.py
"""
import numpy as np

AREA, RANGE, SECS, ZONE = 5000.0, 500.0, 3600, 1000.0
N_ST, N_CO, N_ID, N_ME = 6, 40, 14, 4
N = N_ST + N_CO + N_ID + N_ME
X, NOISE, DRIFT = 0.10, 0.05, 0.001
BROKEN = list(range(N_ST, N_ST + 4))
HACKED = list(range(N_ST + 4, N_ST + 7))

def world(seed=1):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, AREA, (N, 2))
    pos[:N_ST] = [(x, y) for x in (900, 2500, 4100) for y in (1300, 3700)]
    goal = rng.uniform(0, AREA, (N, 2))
    speed = np.r_[np.zeros(N_ST), np.full(N_CO, 15.0), np.full(N_ID, 1.0), np.full(N_ME, 15.0)]
    truth = np.zeros((SECS, 25))
    level = 20.9 + rng.uniform(-0.3, 0.3, 25)
    frames = []
    for t in range(SECS):
        level = level + rng.uniform(-DRIFT, DRIFT, 25)
        truth[t] = level
        d = goal - pos
        dist = np.linalg.norm(d, axis=1) + 1e-9
        pos = pos + d / dist[:, None] * np.minimum(speed, dist)[:, None]
        arrived = dist < 1
        goal[arrived] = rng.uniform(0, AREA, (arrived.sum(), 2))
        frames.append(pos.copy())
    return frames, truth

def zone_of(p):
    return int(min(p[0] // ZONE, 4) * 5 + min(p[1] // ZONE, 4))

def run(mode, frames, truth, seed=3):
    need2 = "witnesses" in mode
    rng = np.random.default_rng(seed)
    bias = np.zeros(N)
    bias[BROKEN] = rng.uniform(0.3, 0.6, len(BROKEN))
    memory = [dict() for _ in range(N)]                 # zone -> (value, time measured)
    reports, banned_at, fixed, banned = np.zeros(N, int), {}, 0, 0
    asks = {(t, d): int(rng.integers(0, 25)) for t in range(30, SECS) for d in range(N_ST, N_ST + N_CO)
            if (t + 7 * d) % 30 == 0}
    pending = []                                         # [asker, zone, t0, replies so far, meeting?]
    stats = dict(shown=0, wrong=0, unknown=0, meetings=0, width=[], wait=[], bytes=0, wrong_late=0, shown_late=0)
    for t in range(SECS):
        p = frames[t]
        if t % 10 == 0:
            for d in range(N):
                z = zone_of(p[d])
                memory[d][z] = (truth[t, z] + rng.uniform(-NOISE, NOISE) + bias[d], t)
        near = np.linalg.norm(p[:, None] - p[None], axis=2) < RANGE
        if "mechanics" in mode:
            for m in range(N - N_ME, N):
                for d in np.flatnonzero(near[m]):
                    if reports[d] >= 2 and d not in banned_at:
                        if d in HACKED:
                            banned_at[d] = t + 60
                            banned += 1
                        elif bias[d]:
                            bias[d] = 0
                            memory[d].clear()
                            fixed += 1
                        reports[d] = 0
        for d in range(N_ST, N_ST + N_CO):
            if (t, d) in asks:
                pending.append([d, asks[(t, d)], t, {}, False])
        still = []
        for item in pending:
            d, z, t0, got, meeting = item
            if (t - t0) % 5 == 0:
                stats["bytes"] += 10
                for o in np.flatnonzero(near[d]):
                    if o == d or o in got or (o in banned_at and t >= banned_at[o]):
                        continue
                    if o in HACKED:
                        got[o] = (truth[t, z] + 0.8 - X, truth[t, z] + 0.8 + X)
                    elif z in memory[o] and t - memory[o][z][1] <= 600:
                        v, tm = memory[o][z]
                        w = X + DRIFT * (t - tm)
                        got[o] = (v - w, v + w)
                    if len(got) >= (6 if meeting else 3):
                        break
                stats["bytes"] += 16 * len(got)
            if not got or (need2 and len(got) < 2):
                if t - t0 < 120:
                    still.append(item)
                elif got:
                    stats["unknown"] += 1
                    stats["wait"].append(t - t0)
                continue
            if mode == "first answer":
                lo, hi = next(iter(got.values()))
            else:
                lo = max(r[0] for r in got.values())
                hi = min(r[1] for r in got.values())
                if lo > hi:                                    # ranges disagree
                    if not meeting:
                        item[4] = True
                        stats["meetings"] += 1
                    if t - t0 < 20 + (t - t0) % 5 and t - t0 < 20:
                        still.append(item)
                        continue
                    ids = list(got)                            # biggest group of replies that all overlap
                    best = []
                    for a in ids:
                        grp = [b for b in ids if got[b][0] <= got[a][1] and got[a][0] <= got[b][1]]
                        lo_g = max(got[b][0] for b in grp)
                        hi_g = min(got[b][1] for b in grp)
                        if lo_g <= hi_g and len(grp) > len(best):
                            best = grp
                    if len(best) >= 2 and len(best) > len(ids) - len(best):
                        lo = max(got[b][0] for b in best)
                        hi = min(got[b][1] for b in best)
                        for b in ids:
                            if b not in best:
                                reports[b] += 1
                    else:
                        stats["unknown"] += 1
                        stats["wait"].append(t - t0)
                        continue
            stats["shown"] += 1
            wrong = not (lo <= truth[t, z] <= hi)
            stats["wrong"] += wrong
            if t >= SECS // 2:
                stats["shown_late"] += 1
                stats["wrong_late"] += wrong
            stats["width"].append(hi - lo)
            stats["wait"].append(t - t0)
        pending = still
    stats["fixed"], stats["banned"] = fixed, banned
    return stats

def main():
    frames, truth = world()
    print(f"Swarm: {N} drones ({N_ST} gas stations, {N_CO} commuters, {N_ID} idlers, {N_ME} mechanics), 1 hour.")
    print(f"Trouble: {len(BROKEN)} broken sensors, {len(HACKED)} hacked drones with real keys.\n")
    print(f"{'asker does':<25}{'answers shown':>14}{'WRONG':>8}{'wrong, 2nd half':>17}{'unknown':>9}{'meetings':>10}"
          f"{'avg range':>11}{'avg wait':>10}{'fixed':>7}{'banned':>8}")
    for mode in ("first answer", "overlap", "+ mechanics", "2 witnesses", "2 witnesses + mechanics"):
        s = run(mode, frames, truth)
        tot = s["shown"] + s["unknown"]
        print(f"{mode:<25}{s['shown']:>14,}{100 * s['wrong'] / s['shown']:>7.1f}%"
              f"{100 * s['wrong_late'] / max(s['shown_late'], 1):>16.1f}%{100 * s['unknown'] / tot:>8.1f}%"
              f"{100 * s['meetings'] / tot:>9.1f}%{'±':>4}{np.mean(s['width']) / 2:.3f}%{np.mean(s['wait']):>8.1f} s"
              f"{s['fixed']:>7}{s['banned']:>8}", flush=True)
    print("\navg range = how precise the shown answer is (smaller is sharper); a single honest fresh reply is ±0.100%")

if __name__ == "__main__":
    main()
