import sys
import sys, numpy as np
sys.argv = ["x", sys.argv[1]]
sys.path.insert(0, "/tmp/claude-0/-home-claude/b94902ff-24b7-5f0f-8e88-a0d253210aaf/scratchpad/tests")
import core_vs_flat_test as T
panel = T.telemetry()
print("AFTER THE FACT (not a prediction): core every K packets, with ask, 10% loss, 20 runs")
print(f"{'K':>4} {'B/upd':>6} {'right%':>7} {'grey%':>6} {'wrong%':>7} {'B per right reading':>20}")
sA = np.mean(T.enc_flat(panel)[0])
rA = []
for sd in range(20):
    lost = np.random.default_rng(1000+sd).random(len(panel)) < 0.10; lost[0]=False
    rA.append(T.score(panel, lost, "A", T.enc_flat(panel)[1])[0])
print(f"{'flat':>4} {sA:6.1f} {np.mean(rA):7.1f} {100-np.mean(rA):6.1f} {0:7.2f} {sA/np.mean(rA)*100:20.1f}")
for K in (2, 3, 5, 10, 20):
    rows = []
    for sd in range(20):
        lost = np.random.default_rng(1000+sd).random(len(panel)) < 0.10; lost[0]=False
        ask = {t+2 for t in range(len(panel)) if lost[t]}
        s, m = T.enc_changes(panel, key_every=K, ask_at_fn=lambda t: t in ask)
        rows.append((np.mean(s), *T.score(panel, lost, "F", m)))
    a = np.mean(rows, 0)
    print(f"{K:4d} {a[0]:6.1f} {a[1]:7.1f} {a[2]:6.1f} {a[3]:7.2f} {a[0]/a[1]*100:20.1f}")
