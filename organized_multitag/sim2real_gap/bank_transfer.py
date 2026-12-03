"""Sim + real-residual-bank augmentation -> test on held-out real experiments (LOO). Compare to real-only SVR."""
import sys, numpy as np, pandas as pd
from audit import load, svr
W = sys.argv[1] if len(sys.argv) > 1 else "100"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
Xa, ya, ma, f = load(f"audit_simall_w{W}.pkl")              # all 85 sim layouts (incl. the 17 real)
Xs, ys, ms, _ = load(f"audit_sim_w{W}.pkl") if W == "100" else load(f"audit_sim_w{W}.pkl")
Xr, yr, mr, _ = load(f"audit_real_improvedv3_w{W}.pkl")
n = len(f)
key = lambda m: list(zip(m.exp.astype(str), m.label_a.astype(int), m.label_b.astype(int)))
shape_of = lambda m: np.array([f"{abs(a)},{abs(b)}" for a, b in zip(m.d_col, m.d_row)])
# residual bank from matched real/sim links of the 17 real layouts
ir = {k: i for i, k in enumerate(key(mr))}
pairs = [(i, ir[k]) for i, k in enumerate(key(ms)) if k in ir]
si, ri = map(np.array, zip(*pairs))
B_th = np.unwrap(2 * (Xr[ri, :n] - Xs[si, :n]), axis=1) / 2
B_la = np.log(Xr[ri, n:]) - np.log(Xs[si, n:])
B_exp = mr.exp.astype(str).to_numpy()[ri]; B_shape = shape_of(mr.iloc[ri]); B_pair = np.array([f"{a}-{b}" for a, b in zip(mr.label_a.iloc[ri], mr.label_b.iloc[ri])])
B_all_shape = np.unique(B_shape)
rng = np.random.default_rng(0)
feat = lambda th, la: np.c_[th % np.pi, np.exp(la)]
sim_shape = shape_of(ma); sim_exp = ma.exp.astype(str).to_numpy(); sim_src = np.array(["real" if int(e) <= 17 else "ext" for e in sim_exp])
sim_pair = np.array([f"{min(a,b)}-{max(a,b)}" for a, b in zip(ma.label_a.astype(int), ma.label_b.astype(int))])
r_exp = mr.exp.astype(str).to_numpy(); r_pair = np.array([f"{min(a,b)}-{max(a,b)}" for a, b in zip(mr.label_a.astype(int), mr.label_b.astype(int))])
res = {}
for setting in ["real-only SVR", "sim clean (zero-shot)", "sim+bank (zero-shot)", "sim+bank + real train"]:
    p = np.full(len(yr), np.nan)
    for e in np.unique(r_exp):
        te = r_exp == e
        # sim training: drop the held-out layout and any label pair it measured
        keep = (sim_exp != e) & ~np.isin(sim_pair, r_pair[te])
        bank = (B_exp != e) & ~np.isin(B_pair, r_pair[te])
        Xtr, ytr = [], []
        if setting != "real-only SVR":
            th0, la0 = Xa[keep, :n], np.log(Xa[keep, n:])
            if "bank" in setting:
                for _ in range(K):
                    th, la = th0.copy(), la0.copy()
                    for s in np.unique(sim_shape[keep]):
                        k = np.flatnonzero(sim_shape[keep] == s)
                        cand = np.flatnonzero(bank & (B_shape == s))
                        if len(cand) == 0: cand = np.flatnonzero(bank)
                        j = rng.choice(cand, len(k))
                        th[k] += B_th[j]; la[k] += B_la[j]
                    Xtr.append(feat(th, la)); ytr.append(ya[keep])
            else:
                Xtr.append(feat(th0, la0)); ytr.append(ya[keep])
        if setting in ("real-only SVR", "sim+bank + real train"):
            tr = (r_exp != e) & ~np.isin(r_pair, r_pair[te])
            reps = 1 if setting == "real-only SVR" else K
            for _ in range(reps): Xtr.append(feat(Xr[tr, :n], np.log(Xr[tr, n:]))); ytr.append(yr[tr])
        m = svr().fit(np.vstack(Xtr), np.concatenate(ytr))
        p[te] = m.predict(feat(Xr[te, :n], np.log(Xr[te, n:])))
    base = np.mean(np.abs(yr - yr.mean()))
    res[setting] = (np.mean(np.abs(p - yr)), 1 - np.sum((p - yr) ** 2) / np.sum((yr - yr.mean()) ** 2), np.corrcoef(p, yr)[0, 1])
    print(f"w{W} {setting:28s} MAE {res[setting][0]:.1f}  R² {res[setting][1]:.2f}  corr {res[setting][2]:.2f}   (mean-pred ~{base:.1f})", flush=True)
