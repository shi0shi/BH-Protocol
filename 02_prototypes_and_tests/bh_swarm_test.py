#!/usr/bin/env python3
"""
bh_swarm_test.py - a swarm of BH drones that share library words: "WANT + ID" / "HAVE + ID + definition".

60 drones over a 5 x 5 km area for 1 hour, radio range 500 m, same movement in every test:
  6 "gas stations"  parked at fixed spots
  40 commuters      fly between random places at 15 m/s; each has a job and needs words to do it
  14 idlers         drift slowly at 1 m/s
Library: 2,000 words. 5 jobs x 300 job words, plus 500 rare words that belong to no job.
Each commuter needs a word about every 20 s: 85% its own job's words, 10% another job's, 5% rare.
If it doesn't have the word, it sends WANT (10 bytes with seal) every 5 s until someone in range
answers with HAVE (14 bytes: id + 3-node definition + seal). Every drone remembers words it learns.

Three ways to give out the library:
  full      every drone carries all 2,000 words; anyone who has it answers
  job only  every drone carries its job's 300 words (stations and idlers get a job too)
  tiers     stations carry all 2,000 (tier 1); commuters their job (tier 2); idlers start empty but
            remember everything they overhear (tier 3, the "community memory"). Only the highest tier
            in range answers, so one WANT gets one HAVE.
Run: python3 bh_swarm_test.py
"""
from collections import OrderedDict

import numpy as np

AREA, RANGE, SECS = 5000.0, 500.0, 3600
N_ST, N_CO, N_ID = 6, 40, 14
N = N_ST + N_CO + N_ID
JOBS, JOB_WORDS, RARE = 5, 300, 500
LIB = JOBS * JOB_WORDS + RARE
DEF_B, WANT_B, HAVE_B = 6, 10, 14
NEW_WORDS = 50                                          # library update during the hour

def movement(seed=1):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, AREA, (N, 2))
    st = [(x, y) for x in (900, 2500, 4100) for y in (1300, 3700)]
    pos[:N_ST] = st
    goal = rng.uniform(0, AREA, (N, 2))
    speed = np.r_[np.zeros(N_ST), np.full(N_CO, 15.0), np.full(N_ID, 1.0)]
    frames = []
    for _ in range(SECS):
        d = goal - pos
        dist = np.linalg.norm(d, axis=1) + 1e-9
        step = np.minimum(speed, dist)
        pos = pos + d / dist[:, None] * step[:, None]
        arrived = dist < 1
        goal[arrived] = rng.uniform(0, AREA, (arrived.sum(), 2))
        frames.append(pos.copy())
    return frames

def needs(seed=2):
    rng = np.random.default_rng(seed)
    job = rng.integers(0, JOBS, N)
    out = []
    for t in range(SECS):
        for d in range(N_ST, N_ST + N_CO):
            if rng.random() < 1 / 20:
                r = rng.random()
                if r < 0.85:
                    j = job[d]
                elif r < 0.95:
                    j = (job[d] + rng.integers(1, JOBS)) % JOBS
                else:
                    out.append((t, d, JOBS * JOB_WORDS + int(rng.zipf(1.5) % RARE)))
                    continue
                out.append((t, d, j * JOB_WORDS + int(rng.zipf(1.5) % JOB_WORDS)))
    return job, out

def simulate(mode, frames, job, need_list):
    base = []
    for d in range(N):
        tier = 1 if d < N_ST else 2 if d < N_ST + N_CO else 3
        if mode == "full" or (mode == "tiers" and tier == 1):
            base.append(set(range(LIB)))
        elif mode == "tiers" and tier == 3:
            base.append(set())
        else:
            base.append(set(range(job[d] * JOB_WORDS, (job[d] + 1) * JOB_WORDS)))
    tiers = [1 if d < N_ST else 2 if d < N_ST + N_CO else 3 for d in range(N)]
    learned = [OrderedDict() for _ in range(N)]
    has = lambda d, w: w in base[d] or w in learned[d]

    def learn(d, w):
        learned[d][w] = 1
        learned[d].move_to_end(w)
        if len(learned[d]) > 300:
            learned[d].popitem(last=False)

    by_t = {}
    for t, d, w in need_list:
        by_t.setdefault(t, []).append((d, w))
    pending, waits, instant, total = [], [], 0, 0
    air, dup, wants_answered = 0, 0, 0
    for t in range(SECS):
        for d, w in by_t.get(t, []):
            total += 1
            if has(d, w):
                instant += 1
            else:
                pending.append([d, w, t])
        if not pending:
            continue
        p = frames[t]
        near = np.linalg.norm(p[:, None] - p[None], axis=2) < RANGE
        still = []
        for d, w, t0 in pending:
            if (t - t0) % 5:
                still.append([d, w, t0])
                continue
            air += WANT_B
            hold = [o for o in np.flatnonzero(near[d]) if o != d and has(o, w)]
            if not hold:
                still.append([d, w, t0])
                continue
            if mode == "tiers":
                top = min(tiers[o] for o in hold)
                hold = [o for o in hold if tiers[o] == top][:1]
            air += HAVE_B * len(hold)
            dup += len(hold) - 1
            wants_answered += 1
            waits.append(t - t0)
            learn(d, w)
            if mode == "tiers":                                # idlers in range overhear and remember
                for o in np.flatnonzero(near[d]):
                    if tiers[o] == 3:
                        learn(o, w)
        pending = still
    store = np.mean([(len(b) + len(l)) * DEF_B for b, l in zip(base, learned)])
    holders = sum(1 for b in base if len(b) == LIB) if mode != "job only" else 0
    update = NEW_WORDS * DEF_B * (N if mode == "full" else holders if mode == "tiers" else N // JOBS)
    return dict(store=store, instant=100 * instant / total, wait=np.mean(waits) if waits else 0,
                slow=100 * np.mean(np.array(waits) > 60) if waits else 0, lost=len(pending),
                air=air / N, dup=dup / max(wants_answered, 1), update=update, total=total)

def main():
    frames = movement()
    job, need_list = needs()
    print(f"Swarm: {N} drones, 1 hour, {len(need_list):,} word needs from commuters\n")
    print(f"{'setup':<10}{'memory/drone':>14}{'had it already':>16}{'avg wait (s)':>14}{'waits > 60 s':>14}"
          f"{'never found':>13}{'air bytes/drone':>17}{'extra answers':>15}{'update 50 words':>17}")
    for mode in ("full", "job only", "tiers"):
        r = simulate(mode, frames, job, need_list)
        print(f"{mode:<10}{r['store'] / 1024:>12.1f}KB{r['instant']:>15.1f}%{r['wait']:>14.1f}{r['slow']:>13.1f}%"
              f"{r['lost']:>13}{r['air']:>17.0f}{r['dup']:>15.2f}{r['update'] / 1024:>15.1f}KB", flush=True)
    print("\nmemory = library words held (6 bytes each); extra answers = duplicate HAVEs per answered WANT;")
    print("update = bytes the base must send so every drone that should hold the 50 new words gets them")

if __name__ == "__main__":
    main()
