"""Sim-trained model on the features sim and real agree on (α̂ level / slope, noised phase slope), zero-shot on real."""
import sys, numpy as np, pandas as pd
from audit import load, svr
from fix_real import tag_gains, TI, G
from sklearn.ensemble import ExtraTreesRegressor
W = sys.argv[1] if len(sys.argv) > 1 else "100"
gains_all = tag_gains(list(G.exp.unique()), "self")      # calibration from link shapes only, no targets
def summ(X, f, meta=None, gains=None):
    n = len(f); th, la = X[:, :n], np.log(X[:, n:])
    if gains is not None:
        la = la - np.array([[gains[q][TI[a]] + gains[q][TI[b]] for q in f] for a, b in zip(meta.T1, meta.T2)])
    fc = f - f.mean(); A = np.c_[fc, np.ones(n)]
    pth = np.linalg.lstsq(A, th.T, rcond=None)[0].T; pla = np.linalg.lstsq(A, la.T, rcond=None)[0].T
    # α̂ in 3 sub-bands too
    sb = [la[:, i::1][:, :0] for i in range(0)]
    thirds = np.c_[la[:, : n // 3].mean(1), la[:, n // 3: 2 * n // 3].mean(1), la[:, 2 * n // 3:].mean(1)]
    return {"slope": np.degrees(pth[:, :1]), "lvl": pla[:, 1:], "aslope": pla[:, :1] * 100, "thirds": thirds}
Xs, ys, ms, f = load(f"audit_simall_w{W}.pkl"); Xr, yr, mr, _ = load(f"audit_real_improvedv3_w{W}.pkl")
Ss, Sr = summ(Xs, f), summ(Xr, f, mr, gains_all); Sr0 = summ(Xr, f)
rng = np.random.default_rng(0)
er = mr.exp.astype(int).to_numpy(); shift = er >= 16
def evaluate(name, cols, slope_noise=0.0, gain_noise_db=0.0, K=5, model="SVR", real=Sr):
    F = lambda S: np.hstack([S[c] for c in cols])
    Xtr, ytr = [], []
    for _ in range(K):
        S = {k: v.copy() for k, v in Ss.items()}
        if "slope" in S: S["slope"] = S["slope"] + rng.normal(0, slope_noise, S["slope"].shape)
        g = rng.normal(0, gain_noise_db / 20 * np.log(10), (len(ys), 1))
        S["lvl"] = S["lvl"] + g; S["thirds"] = S["thirds"] + g
        Xtr.append(F(S)); ytr.append(ys)
    m = (svr() if model == "SVR" else ExtraTreesRegressor(400, min_samples_leaf=5, random_state=0)).fit(np.vstack(Xtr), np.concatenate(ytr))
    p = m.predict(F(real))
    out = []
    for nm, s in [("all real", np.ones(len(yr), bool)), ("exps 16-17", shift)]:
        y = yr[s]; q = p[s]
        out.append(f"{nm}: MAE {np.mean(np.abs(q - y)):5.1f} (mean {np.mean(np.abs(y - ys.mean())):5.1f}, own-mean {np.mean(np.abs(y - y.mean())):5.1f}) corr {np.corrcoef(q, y)[0,1]:5.2f}")
    print(f"w{W} {name:52s} | " + " | ".join(out))
evaluate("phase slope + α lvl + α slope (clean sim)", ["slope", "lvl", "aslope"], K=1)
evaluate("phase slope(σ0.5) + α lvl + α slope", ["slope", "lvl", "aslope"], 0.5)
evaluate("phase slope(σ0.5) + α lvl + α slope + gain σ1.6dB", ["slope", "lvl", "aslope"], 0.5, 1.6)
evaluate("α lvl + α slope", ["lvl", "aslope"])
evaluate("α thirds", ["thirds"])
evaluate("phase slope(σ0.5) + α thirds + gainσ1.6", ["slope", "thirds"], 0.5, 1.6)
evaluate("phase slope(σ0.5) + α lvl + α slope [no real gain cal]", ["slope", "lvl", "aslope"], 0.5, real=Sr0)
evaluate("ExtraTrees phase slope(σ0.5) + α lvl/slope", ["slope", "lvl", "aslope"], 0.5, 1.6, model="ET")
