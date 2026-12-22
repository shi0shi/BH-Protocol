#!/usr/bin/env python3
"""
bh_power_auto.py - measures BH decode power for you (no writing numbers down).

How it works:
  HWiNFO (free, Windows) can save every sensor reading to a CSV file while it runs. This script
  runs the BH decode loop in timed rounds: IDLE, LOAD, IDLE, LOAD ... and remembers exactly when each
  round started and stopped. Afterwards it opens HWiNFO's file, matches the times, averages the
  "CPU Package Power" for each round, and works out the energy per BH node. Works on Intel and AMD.

Steps (Windows):
  1. Install HWiNFO, open it in "Sensors-only" mode.
  2. In the sensors window press the "Logging start" button (the little page icon at the bottom),
     save the file, e.g. power_log.csv. Leave HWiNFO running.
  3. Close other programs. Plug the laptop in. Then run, in this folder:
         python bh_power_auto.py run
     It takes about 7 minutes (3 rounds of 60 s idle + 60 s load, plus a last idle). Don't touch the PC.
  4. Stop logging in HWiNFO. Then run:
         python bh_power_auto.py score power_log.csv
  It prints the result and saves it to power_result.txt.

Options:  run --secs 60 --rounds 3 --pin      (--pin = run on one core; needs: pip install psutil)
          score <csv> --column "CPU Package Power [W]"   (if your column has a different name)
Keep this file next to gravity_rule_v2.py and bh_power_test_loop.py.
"""
import csv
import datetime as dt
import json
import os
import platform
import sys
import time

from bh_power_test_loop import MESSAGE_POOL, decode_message, encode_message

PHASES_FILE = "power_phases.json"
SETTLE = 5                      # ignore the first 5 s of every round (the CPU is still changing speed)


def arg(name, default):
    if name in sys.argv:
        return type(default)(sys.argv[sys.argv.index(name) + 1])
    return default


def run():
    secs, rounds = arg("--secs", 60), arg("--rounds", 3)
    if "--pin" in sys.argv:
        try:
            import psutil
            psutil.Process().cpu_affinity([1])
            print("Pinned to core 1.")
        except Exception as e:                                         # noqa: BLE001
            print(f"(Could not pin to one core: {e}. Carrying on without it.)")
    pool = [encode_message(m) for m in MESSAGE_POOL]
    phases = []
    total = (2 * rounds + 1) * secs
    print(f"BH power test: {rounds} rounds of {secs} s idle + {secs} s load, then {secs} s idle "
          f"(about {total / 60:.0f} min). Make sure HWiNFO is LOGGING. Don't use the PC until it says done.\n")
    for r in range(rounds + 1):
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] idle {r + 1} ...", flush=True)
        time.sleep(secs)
        phases.append(dict(kind="idle", start=t0, end=time.time()))
        if r == rounds:
            break
        print(f"[{time.strftime('%H:%M:%S')}] LOAD {r + 1}: decoding BH messages ...", flush=True)
        t0 = time.time()
        nodes = decodes = i = 0
        stop = t0 + secs
        while True:
            for _ in range(2000):                                      # check the clock every 2,000 decodes
                p = pool[i % len(pool)]
                decode_message(p)
                nodes += len(p)
                i += 1
            decodes += 2000
            if time.time() >= stop:
                break
        t1 = time.time()
        phases.append(dict(kind="load", start=t0, end=t1, nodes=nodes, decodes=decodes))
        print(f"    {nodes:,} nodes in {t1 - t0:.1f} s ({(t1 - t0) / nodes * 1e9:.0f} ns per node)", flush=True)
    info = dict(machine=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
                secs=secs, rounds=rounds, pinned="--pin" in sys.argv, phases=phases)
    with open(PHASES_FILE, "w") as f:
        json.dump(info, f, indent=1)
    print(f"\nDone. Stop HWiNFO logging, then run:  python bh_power_auto.py score <your HWiNFO csv>")


def parse_time(date_s, time_s):
    for df in ("%d.%m.%Y", "%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y"):
        for tf in ("%H:%M:%S.%f", "%H:%M:%S"):
            try:
                return dt.datetime.strptime(f"{date_s.strip()} {time_s.strip()}", f"{df} {tf}").timestamp()
            except ValueError:
                pass
    return None


def score():
    path = sys.argv[2]
    info = json.load(open(arg("--phases", PHASES_FILE)))
    want = arg("--column", "CPU Package Power")
    rows = list(csv.reader(open(path, encoding="latin-1", newline="")))
    head = rows[0]
    di = next(i for i, h in enumerate(head) if h.strip().lower() == "date")
    ti = next(i for i, h in enumerate(head) if h.strip().lower() == "time")
    cols = [i for i, h in enumerate(head) if want.lower() in h.lower()]
    if not cols:
        sys.exit(f"No column containing '{want}'. Power-looking columns in this file: "
                 + ", ".join(h for h in head if "[W]" in h)[:600])
    ci = cols[0]
    pts = []
    for r in rows[1:]:
        try:
            t = parse_time(r[di], r[ti])
            pts.append((t, float(r[ci])))
        except (ValueError, IndexError, TypeError):
            continue                                                   # HWiNFO repeats the header at the end
    pts = [p for p in pts if p[0] is not None]
    if not pts:
        sys.exit("Could not read any times/values from the CSV.")

    settle = min(SETTLE, info["secs"] / 4)

    def avg(a, b):
        v = [w for t, w in pts if a + settle <= t <= b]
        return (sum(v) / len(v), len(v)) if v else (None, 0)

    ph = info["phases"]
    lines = [f"BH decode power test  ({head[ci].strip()}, {info['machine']}, {info['cpu']}, Python {info['python']}"
             f"{', pinned to one core' if info['pinned'] else ''})", ""]
    per_node = []
    for k, p in enumerate(ph):
        if p["kind"] != "load":
            continue
        before, after = ph[k - 1], ph[k + 1]
        li, ln = avg(p["start"], p["end"])
        bi, _ = avg(before["start"], before["end"])
        ai, _ = avg(after["start"], after["end"])
        if None in (li, bi, ai):
            lines.append(f"Round {len(per_node) + 1}: missing readings (was HWiNFO logging the whole time?)")
            continue
        idle = (bi + ai) / 2
        dur = p["end"] - p["start"] - settle
        nodes = p["nodes"] * dur / (p["end"] - p["start"])
        e = (li - idle) * dur / nodes
        per_node.append(e)
        lines.append(f"Round {len(per_node)}: idle {idle:.2f} W, load {li:.2f} W ({ln} readings), extra {li - idle:.2f} W, "
                     f"{e * 1e6:.3f} microjoules per node")
    if per_node:
        m = sum(per_node) / len(per_node)
        spread = (max(per_node) - min(per_node)) / 2
        lines += ["", f"RESULT: {m * 1e6:.3f} microjoules per node (+- {spread * 1e6:.3f} across {len(per_node)} rounds)",
                  "If the +- is bigger than half the result, the PC was too noisy: close more programs and run again."]
    txt = "\n".join(lines)
    print(txt)
    open("power_result.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run()
    elif len(sys.argv) > 2 and sys.argv[1] == "score":
        score()
    else:
        print(__doc__)
