import numpy as np, pandas as pd
from audit import load, loo
Xs, ys, ms, f = load("audit_sim_w100.pkl"); Xr, yr, mr, _ = load("audit_real_improvedv3_w100.pkl")
key = lambda m: list(zip(m.exp.astype(str), m.label_a.astype(int), m.label_b.astype(int)))
ir = {k: i for i, k in enumerate(key(mr))}
idx = [(i, ir[k]) for i, k in enumerate(key(ms)) if k in ir]
si, ri = map(np.array, zip(*idx))
Xs, ys, ms = Xs[si], ys[si], ms.iloc[si].reset_index(drop=True); Xr, yr, mr = Xr[ri], yr[ri], mr.iloc[ri].reset_index(drop=True)
print("matched links", len(si), " target identical:", np.allclose(ys, yr, atol=3), np.abs(ys - yr).max().round(1))
n = len(f); fc = f - f.mean(); A = np.c_[fc, np.ones(n)]
# deltas: phase (unwrapped, mod π handled by wrap to (-π/2, π/2] per freq after unwrapping the diff), log alpha
dth = np.unwrap(2 * (Xr[:, :n] - Xs[:, :n]), axis=1) / 2
dla = np.log(Xr[:, n:]) - np.log(Xs[:, n:])
def parts(d):
    p = np.linalg.lstsq(A, d.T, rcond=None)[0].T; return p[:, 1:2] + 0 * fc, p[:, :1] * fc, d - p @ A.T   # offset, slope, ripple
th_off, th_slope, th_rip = parts(dth); la_off, la_slope, la_rip = parts(dla)
shape = np.array([f"{abs(a)},{abs(b)}" for a, b in zip(ms.d_col, ms.d_row)])
rng = np.random.default_rng(0)
def perm():
    p = np.arange(len(ys))
    for s in np.unique(shape):
        k = np.flatnonzero(shape == s); p[k] = rng.permutation(k)
    return p
def run(comp, reps=5):
    out = []
    for _ in range(reps):
        p = perm()
        th = Xs[:, :n] + sum(c[p] for c in comp.get("th", [])); la = np.log(Xs[:, n:]) + sum(c[p] for c in comp.get("la", []))
        out.append(loo(np.c_[th % np.pi, np.exp(la)], ys, ms)[0])
    return np.mean(out)
print("sim clean %.1f | real %.1f" % (loo(np.c_[Xs[:, :n] % np.pi, Xs[:, n:]], ys, ms)[0], loo(np.c_[Xr[:, :n] % np.pi, Xr[:, n:]], yr, mr)[0]))
for name, comp in [("all real nuisance", {"th": [dth], "la": [dla]}),
                   ("phase offset only", {"th": [th_off]}), ("phase slope only", {"th": [th_slope]}), ("phase ripple only", {"th": [th_rip]}),
                   ("α level only", {"la": [la_off]}), ("α slope only", {"la": [la_slope]}), ("α ripple only", {"la": [la_rip]}),
                   ("phase all", {"th": [dth]}), ("α all", {"la": [dla]})]:
    print(f"sim + {name:20s} MAE {run(comp):.1f}")
