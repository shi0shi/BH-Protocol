#!/usr/bin/env python3
"""
bh_swarm_always_test.py - zero blanks, zero old data, zero wrong: "always a range".

Same swarm, zones, drift, broken sensors and hacked drones as bh_swarm_range_test.py.

New rule 1, ALWAYS A RANGE (Shio, October 17: never a blank screen, never old data):
  every drone starts the mission with a sealed map of every zone (the base's readings at t = 0).
  Any trusted answer it gets later goes into that map. A map entry is never shown as-is: it is shown
  as the range it still GUARANTEES now, widened by the most the oxygen could have drifted since
  (0.001 % per second). So the screen shows that guaranteed range the moment a question is asked,
  and narrows it when trusted replies arrive. A trusted reply that doesn't overlap the guaranteed
  range is refused (it can't be true) and its sender is reported.
New rule 2, BOUNCERS (Shio, October 17): the 6 gas stations spot-check every drone that comes within
  range: "what is the oxygen in my zone?" A drone whose range doesn't overlap the station's own fresh
  reading is shut out (ban list, reaches everyone 60 s later) until a mechanic clears it.
  A drone that passes gets a "checked" stamp for 10 minutes. With bouncers, only stamped drones (plus
  gas stations and mechanics) may sharpen a screen; unstamped replies are not trusted.
  Mechanics recalibrate broken sensors (and let them back in); hacked drones stay banned.
WRONG = any range ever shown that does not contain the real value.
Run: python3 bh_swarm_always_test.py
"""
import numpy as np

from bh_swarm_range_test import (BROKEN, DRIFT, HACKED, N, N_CO, N_ME, N_ST, NOISE, RANGE, SECS, X, world,
                                 zone_of)

def run(need2, mechanics, bouncers, always, frames, truth, seed=3):
    rng = np.random.default_rng(seed)
    bias = np.zeros(N)
    bias[BROKEN] = rng.uniform(0.3, 0.6, len(BROKEN))
    memory = [dict() for _ in range(N)]
    conf = [{z: (truth[0, z] - X, truth[0, z] + X, 0) for z in range(25)} for _ in range(N)]
    reports, shut, fixed, banned, checked, stamp = np.zeros(N, int), {}, 0, set(), {}, {}
    asks = {(t, d): int(rng.integers(0, 25)) for t in range(30, SECS) for d in range(N_ST, N_ST + N_CO)
            if (t + 7 * d) % 30 == 0}
    st_zone = {s: None for s in range(N_ST)}
    S = dict(sharp_w=[], q=0, shown=0, wrong=0, unknown=0, first_w=[], final_w=[], narrowed=0, wait=[], wrong_late=0, shown_late=0)

    def guaranteed(d, z, t):
        lo, hi, tc = conf[d][z]
        w = DRIFT * (t - tc)
        return lo - w, hi + w

    def show(lo, hi, z, t, first):
        S["shown"] += 1
        bad = not (lo - 1e-9 <= truth[t, z] <= hi + 1e-9)
        S["wrong"] += bad
        if t >= SECS // 2:
            S["shown_late"] += 1
            S["wrong_late"] += bad
        (S["first_w"] if first else S["final_w"]).append(hi - lo)

    def ignored(o, t):
        return o in shut and t >= shut[o]

    pending = []
    for t in range(SECS):
        p = frames[t]
        if t % 10 == 0:
            for d in range(N):
                z = zone_of(p[d])
                memory[d][z] = (truth[t, z] + rng.uniform(-NOISE, NOISE) + bias[d], t)
                if d < N_ST:
                    st_zone[d] = z
        near = np.linalg.norm(p[:, None] - p[None], axis=2) < RANGE
        if bouncers:
            for s in range(N_ST):
                zs = st_zone[s]
                sv, _ = memory[s][zs]
                for d in np.flatnonzero(near[s]):
                    if d < N_ST or d in shut or t - checked.get(d, -999) < 300:
                        continue
                    if d in HACKED:
                        v = truth[t, zs] + 0.8
                    elif zs in memory[d] and t - memory[d][zs][1] <= 60:
                        v = memory[d][zs][0]
                    else:
                        continue
                    checked[d] = t
                    if abs(v - sv) > 2 * X:                 # ranges don't overlap: not getting in
                        shut[d] = t + 60
                    else:
                        stamp[d] = t                        # checked and OK: may sharpen screens
        if mechanics:
            for m in range(N - N_ME, N):
                for d in np.flatnonzero(near[m]):
                    if reports[d] >= 2 or (d in shut and d not in banned):
                        if d in HACKED:
                            shut.setdefault(d, t + 60)
                            banned.add(d)
                        elif bias[d]:
                            bias[d] = 0
                            memory[d].clear()
                            fixed += 1
                            shut.pop(d, None)
                            stamp[d] = t
                        else:
                            shut.pop(d, None)               # wrongly suspected: cleared
                        reports[d] = 0
        for d in range(N_ST, N_ST + N_CO):
            if (t, d) in asks:
                z = asks[(t, d)]
                S["q"] += 1
                pending.append([d, z, t, {}])
                if always:
                    show(*guaranteed(d, z, t), z, t, True)
        still = []
        for item in pending:
            d, z, t0, got = item
            if (t - t0) % 5 == 0:
                for o in np.flatnonzero(near[d]):
                    if o == d or o in got or ignored(o, t):
                        continue
                    if bouncers and N_ST <= o < N - N_ME and t - stamp.get(o, -10 ** 9) > 600:
                        continue                            # no fresh stamp: not trusted to sharpen
                    if o in HACKED:
                        got[o] = (truth[t, z] + 0.8 - X, truth[t, z] + 0.8 + X)
                    elif z in memory[o] and t - memory[o][z][1] <= 600:
                        v, tm = memory[o][z]
                        w = X + DRIFT * (t - tm)
                        got[o] = (v - w, v + w)
                    if len(got) >= 3:
                        break
            if always:                                       # a reply that can't be true is refused
                glo, ghi = guaranteed(d, z, t)
                for o in [o for o, r in got.items() if r[1] < glo or r[0] > ghi]:
                    reports[o] += 2
                    del got[o]
            ok = len(got) >= (2 if need2 else 1)
            lo = max((r[0] for r in got.values()), default=0)
            hi = min((r[1] for r in got.values()), default=-1)
            if ok and lo > hi:                               # replies disagree: biggest agreeing group
                ids = list(got)
                best = []
                for a in ids:
                    grp = [b for b in ids if got[b][0] <= got[a][1] and got[a][0] <= got[b][1]]
                    if max(got[b][0] for b in grp) <= min(got[b][1] for b in grp) and len(grp) > len(best):
                        best = grp
                if len(best) >= (2 if need2 else 1) and len(best) > len(ids) - len(best):
                    for b in ids:
                        if b not in best:
                            reports[b] += 1
                    lo = max(got[b][0] for b in best)
                    hi = min(got[b][1] for b in best)
                else:
                    ok = False
            if not ok:
                if t - t0 < 120:
                    still.append(item)
                elif always:
                    show(*guaranteed(d, z, t), z, t, False)
                else:
                    S["unknown"] += 1
                continue
            if always:
                glo, ghi = guaranteed(d, z, t)
                lo, hi = max(lo, glo), min(hi, ghi)
            show(lo, hi, z, t, False)
            S["sharp_w"].append(hi - lo)
            conf[d][z] = (lo, hi, t)
            S["narrowed"] += 1
            S["wait"].append(t - t0)
        pending = still
    S["fixed"], S["banned"] = fixed, len(banned)
    return S

def main():
    frames, truth = world()
    print(f"Swarm: {N} drones, 1 hour; 4 broken sensors, 3 hacked drones with real keys. All with 4 mechanics.\n")
    print(f"{'rules':<44}{'WRONG':>7}{'2nd half':>10}{'blank':>7}{'shown at once':>15}"
          f"{'sharpened':>11}{'wait to sharpen':>17}{'fixed/banned':>14}")
    rows = [("two witnesses, no fallback", True, True, False, False),
            ("two witnesses + always a range", True, True, False, True),
            ("two witnesses + always a range + bouncers", True, True, True, True),
            ("overlap + always a range + bouncers", False, True, True, True),
            ("overlap + always a range, no bouncers", False, True, False, True)]
    for label, need2, mech, bounce, always in rows:
        S = run(need2, mech, bounce, always, frames, truth)
        first = f"±{np.mean(S['first_w']) / 2:.2f}%" if S["first_w"] else "no"
        print(f"{label:<44}{100 * S['wrong'] / S['shown']:>6.1f}%{100 * S['wrong_late'] / max(S['shown_late'], 1):>9.1f}%"
              f"{100 * S['unknown'] / S['q']:>6.0f}%{first:>15}"
              f"{100 * S['narrowed'] / S['q']:>9.0f}% to ±{np.mean(S['sharp_w']) / 2:.2f}%"
              f"{np.mean(S['wait']):>9.0f} s{S['fixed']:>9}/{S['banned']}", flush=True)
    print("\nshown at once = the guaranteed range on screen the moment the question is asked (0 s);")
    print("sharpened = questions where trusted replies then narrowed it (and to what); blank = no range at all")

if __name__ == "__main__":
    main()
