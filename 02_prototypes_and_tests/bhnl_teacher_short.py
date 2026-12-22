"""Does the teacher help a NEW pump that has only a little normal data of its own?"""
import sys, time, numpy as np
sys.argv = ["x", "realdata/SKAB/data"]
import bhnl_teacher_test as T
from bhnl_skab_test import TRAIN, Q, K, load, windows, quantize, ae_score, alarms, f1_far_mar
t0 = time.time()
data = load("realdata/SKAB/data"); free = T.load_free("realdata/SKAB/data")
norm = [((X - X[:TRAIN].mean(0)) / (X[:TRAIN].std(0) + 1e-9), y) for _, X, y in data]
freez = (free - free.mean(0)) / (free.std(0) + 1e-9)
out = ["A NEW PUMP with only a little normal data of its own (test still starts at second 400, same scoring)", "",
       f"{'own normal data':>16}{'BHNL alone':>14}{'taught by teacher':>19}{'pooled, no teacher':>20}   (F1, higher = better)"]
for OWN in (60, 120, 400):
    # the educator only sees OTHER pumps (leave this pump out) - the honest "new pump" case
    res = {"alone": ([], []), "taught": ([], []), "self": ([], [])}
    for k, (Z, y) in enumerate(norm):
        # each pump is normalised by its own first OWN seconds only
        mu, sd = Z[:OWN].mean(0), Z[:OWN].std(0) + 1e-9
        Zk = (Z - mu) / sd
        others = [w for j, (Zo, _) in enumerate(norm) if j != k for w in [Zo]]
        if k % 12 == 0:                                   # re-train the educator now and then (leave-out of block)
            pool_t = np.concatenate([windows(Zo[:TRAIN], T.TW) for j, (Zo, _) in enumerate(norm) if not (k <= j < k + 12)]
                                    + [windows(freez, T.TW)])
            rng = np.random.default_rng(0)
            teacher = T.train_mlp(T.mlp_init([T.TW * 8, 64, 16, 64, T.TW * 8], rng), pool_t, pool_t, steps=3000)
            lin = pool_t.reshape(len(pool_t), T.TW, 8)[:, T.TW - T.SW:, :].reshape(len(pool_t), T.SW * 8)
            lout = T.mlp_fwd(teacher, pool_t)[-1].reshape(len(pool_t), T.TW, 8)[:, T.TW - T.SW:, :].reshape(len(pool_t), T.SW * 8)
            taught0 = T.train_ae_to(lin, lout, T.SH, steps=2000)
            self0 = T.train_ae_to(lin, lin, T.SH, steps=2000)
        tr = windows(Zk[:OWN], T.SW)
        for name, P0, steps, lr in (("alone", None, 1500, 0.01), ("taught", taught0, 300, 0.003), ("self", self0, 300, 0.003)):
            P = T.train_ae_to(tr, tr, T.SH, P=P0, steps=steps, lr=lr)
            P, _ = quantize(P)
            ucl = np.quantile(ae_score(P, tr, T.SW), Q) * K
            res[name][1].append(alarms(ae_score(P, windows(Zk[TRAIN - T.SW + 1:], T.SW), T.SW), ucl, T.HOLD))
            res[name][0].append(y[TRAIN:])
    r = {n: f1_far_mar(*v) for n, v in res.items()}
    out.append(f"{f'{OWN} s':>16}{r['alone'][0]:>14.2f}{r['taught'][0]:>19.2f}{r['self'][0]:>20.2f}"
               f"   false alarms {r['alone'][1]:.0f}% / {r['taught'][1]:.0f}% / {r['self'][1]:.0f}%")
    print(out[-1], f"{time.time() - t0:.0f}s", flush=True)
out += ["", "Here the educator never saw the pump being tested (it learned from the OTHER pumps' normal data).",
        "All brains: 5-bit weights in BH nodes, 286 bytes; alarm line from the pump's own normal data only."]
open("bhnl_teacher_short_results.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
