"""Oracles and the shifted-layout test: how much of the target is fixed by within-block geometry or by tag identity,
and how every model does when trained on experiments 1-15 (rows 0-4) and tested on 16-17 (rows shifted)."""
import sys, numpy as np
from audit import load, loo, svr
from fix_real import tag_gains
from fix_real2 import feats
from sklearn.ensemble import RandomForestRegressor
rf = lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=0)
for name in sys.argv[1:] or ["audit_sim_w100.pkl", "audit_real_improvedv3_w100.pkl", "audit_sim_w200.pkl", "audit_real_improvedv3_w200.pkl"]:
    X, y, meta, f = load(name)
    la, lb = meta.label_a.astype(int), meta.label_b.astype(int)
    (ca, ra), (cb, rb) = np.divmod(la - 1, 8), np.divmod(lb - 1, 8)
    geo = np.c_[np.minimum(ra, rb), np.maximum(ra, rb), np.abs(ca - cb), (ca - cb) * (ra - rb) >= 0].astype(float)
    tags = sorted(set(meta.T1) | set(meta.T2)); ti = {t: i for i, t in enumerate(tags)}
    O = np.zeros((len(y), len(tags))); O[np.arange(len(y)), meta.T1.map(ti)] = 1; O[np.arange(len(y)), meta.T2.map(ti)] = 1
    print(f"\n{name}")
    for k, Z in [("within-block geometry oracle", geo), ("tag-ID-only", O), ("length-only", meta[["length_cm"]].to_numpy(float))]:
        m, b, r = loo(Z, y, meta, rf); print(f"  LOO-dedup {k:30s} MAE {m:5.1f}  R² {r:5.2f}  (mean {b:.1f})")
    e = meta.exp.astype(int).to_numpy(); pair = np.array(["-".join(map(str, sorted(p))) for p in zip(la, lb)])
    te = e >= 16; tr = (e <= 15) & ~np.isin(pair, pair[te])
    out = {"mean of train": np.full(te.sum(), y[tr].mean()), "tag-ID-only": rf().fit(O[tr], y[tr]).predict(O[te])}
    gains = tag_gains([str(x) for x in range(1, 16)], "self") if "real" in name else None
    for kind in ["raw θ mod π + α", "cos/sin 2θ + logα"]:
        Xf = feats(X, meta, f, None, kind); out[f"SVR {kind}"] = svr().fit(Xf[tr], y[tr]).predict(Xf[te])
        if gains is not None:
            Xg = feats(X, meta, f, gains, kind); out[f"SVR {kind} + tag-gain cal"] = svr().fit(Xg[tr], y[tr]).predict(Xg[te])
    print(f"  shift test: train exps 1-15 ({tr.sum()}), test 16-17 ({te.sum()})")
    for k, p in out.items():
        c = np.corrcoef(p, y[te])[0, 1] if p.std() > 0 else float("nan")
        print(f"    {k:40s} MAE {np.mean(np.abs(p - y[te])):5.1f}  corr {c:5.2f}")
