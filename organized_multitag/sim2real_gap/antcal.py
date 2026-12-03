import numpy as np, pandas as pd
from audit import load, svr
from fix_real import G, tag_gains, TI
# real per-link θ (circular mean) and log α from G (all links, all lengths); shape incl. orientation sign
c1, r1 = np.divmod(G.lab1.astype(int) - 1, 8); c2, r2 = np.divmod(G.lab2.astype(int) - 1, 8)
G["oshape"] = [f"{abs(a)},{b}" for a, b in zip(c1 - c2, np.sign(c1 - c2 + 0.1) * (r1 - r2))]
def shape_cal(train_exps, gains):
    """mean over training links of each oriented shape: complex 2θ response and log α (after tag gains), per freq"""
    s = G[G.exp.isin(train_exps)].copy()
    s["lac"] = s.la - [gains[f][TI[a]] + gains[f][TI[b]] for f, a, b in zip(s.freq, s.T1, s.T2)]
    s["z"] = np.exp(2j * s.th_r)
    # remove each link's own mean phase & level so the shape mean captures only the frequency shape
    s["z"] = s.z / s.groupby(["exp", "T1", "T2"]).z.transform("mean").pipe(lambda m: m / np.abs(m))
    s["lac"] = s.lac - s.groupby(["exp", "T1", "T2"]).lac.transform("mean")
    zc = s.groupby(["oshape", "freq"]).z.mean(); lc = s.groupby(["oshape", "freq"]).lac.mean()
    return pd.Series(np.angle(zc.to_numpy()) / 2, index=zc.index), lc
def apply(X, meta, f, gains, cal):
    n = len(f); th, la = X[:, :n].copy(), np.log(X[:, n:])
    la -= np.array([[gains[q][TI[a]] + gains[q][TI[b]] for q in f] for a, b in zip(meta.T1, meta.T2)])
    if cal is not None:
        ph, lc = cal
        for i, (a, b, ca, ra, cb, rb) in enumerate(zip(meta.T1, meta.T2, *np.divmod(meta.label_a.astype(int) - 1, 8), *np.divmod(meta.label_b.astype(int) - 1, 8))):
            pass
        la_lab = np.divmod(meta.label_a.astype(int).to_numpy() - 1, 8); lb_lab = np.divmod(meta.label_b.astype(int).to_numpy() - 1, 8)
        # G's lab1/lab2 orientation = T1/T2 order; meta label_a/b may be sorted -> use T1/T2 positions via G lookup
        key = G.drop_duplicates(["exp", "T1", "T2"]).set_index(["exp", "T1", "T2"]).oshape
        for i, (e, t1, t2) in enumerate(zip(meta.exp.astype(str), meta.T1, meta.T2)):
            s = key.get((e, t1, t2))
            if s is None or (s, int(f[0])) not in ph.index: continue
            th[i] -= ph.loc[s].reindex(f).to_numpy(); la[i] -= lc.loc[s].reindex(f).to_numpy()
    return np.c_[np.cos(2 * th), np.sin(2 * th), la]
for name in ["audit_real_improvedv3_w100.pkl", "audit_real_improvedv3_w200.pkl"]:
    X, y, meta, f = load(name); meta = meta.assign(exp=meta.exp.astype(str)); e = meta.exp.astype(int).to_numpy()
    pair = np.array(["-".join(map(str, sorted(p))) for p in zip(meta.label_a, meta.label_b)])
    for use in [False, True]:
        # LOO-dedup
        p = np.full(len(y), np.nan)
        for h in np.unique(meta.exp):
            te = meta.exp.to_numpy() == h; tr = (~te) & ~np.isin(pair, pair[te])
            tex = [x for x in G.exp.unique() if x != h]; g = tag_gains(tex, "self")
            Xf = apply(X, meta, f, g, shape_cal(tex, g) if use else None)
            p[te] = svr().fit(Xf[tr], y[tr]).predict(Xf[te])
        loo = (np.mean(np.abs(p - y)), 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))
        # shift test
        te = e >= 16; tr = (e <= 15) & ~np.isin(pair, pair[te]); tex = [str(x) for x in range(1, 16)]; g = tag_gains(tex, "self")
        Xf = apply(X, meta, f, g, shape_cal(tex, g) if use else None)
        q = svr().fit(Xf[tr], y[tr]).predict(Xf[te])
        print(f"{name} {'+antenna/shape cal' if use else 'gain cal only    '}: LOO MAE {loo[0]:.1f} R² {loo[1]:.2f} | shift test MAE {np.mean(np.abs(q - y[te])):.1f} "
              f"(mean {np.mean(np.abs(y[tr].mean() - y[te])):.1f}) corr {np.corrcoef(q, y[te])[0,1]:.2f}")
