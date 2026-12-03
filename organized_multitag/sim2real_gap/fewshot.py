"""Few-shot in-situ calibration on the shifted layouts: train on exps 1-15, then for exp 16 / 17 reveal k labelled links
(random, repeated 200x) and predict the rest. Compare RF-model + per-site offset vs label-only baselines."""
import numpy as np
from audit import load, svr
from fix_real import tag_gains
from fix_real2 import feats
from sklearn.ensemble import RandomForestRegressor
rng = np.random.default_rng(0)
for name in ["audit_real_improvedv3_w100.pkl", "audit_real_improvedv3_w200.pkl"]:
    X, y, meta, f = load(name); e = meta.exp.astype(int).to_numpy()
    pair = np.array(["-".join(map(str, sorted(p))) for p in zip(meta.label_a, meta.label_b)])
    g = tag_gains([str(x) for x in range(1, 16)], "self")
    Xf = feats(X, meta, f, g, "cos/sin 2θ + logα")
    print(name)
    for site in [16, 17]:
        te = np.flatnonzero(e == site); tr = np.flatnonzero((e <= 15) & ~np.isin(pair, pair[te]))
        m = svr().fit(Xf[tr], y[tr]); p = m.predict(Xf[te])
        for k in [3, 5, 10]:
            if k >= len(te) - 3: continue
            r = {"mean of k labels": [], "model + offset from k": [], "model + local refit (k)": []}
            for _ in range(200):
                kk = rng.choice(len(te), k, replace=False); rest = np.setdiff1d(np.arange(len(te)), kk)
                yk, yr = y[te][kk], y[te][rest]
                r["mean of k labels"].append(np.mean(np.abs(yk.mean() - yr)))
                off = np.mean(yk - p[kk]); r["model + offset from k"].append(np.mean(np.abs(p[rest] + off - yr)))
                w = np.r_[np.ones(len(tr)), np.full(k, 20.0)]
                m2 = svr().fit(np.r_[Xf[tr], Xf[te][kk]], np.r_[y[tr], yk], **{"svr__sample_weight": w})
                r["model + local refit (k)"].append(np.mean(np.abs(m2.predict(Xf[te][rest]) - yr)))
            print(f"  exp {site} ({len(te)} links) k={k:2d}: " + "  ".join(f"{a} {np.mean(b):5.1f}" for a, b in r.items()))
