import sys, numpy as np, pandas as pd
from audit import load, svr
from fix_real import G, tag_gains, TI
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.compose import TransformedTargetRegressor
MODELS = {"SVR": svr,
          "ExtraTrees": lambda: ExtraTreesRegressor(500, min_samples_leaf=3, max_features=0.3, random_state=0),
          "Ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30)))}
def feats(X, meta, freqs, gains, kind):
    n = len(freqs); th, la = X[:, :n], np.log(X[:, n:])
    if gains is not None:
        la = la - np.array([[gains[f][TI[a]] + gains[f][TI[b]] for f in freqs] for a, b in zip(meta.T1, meta.T2)])
    if kind == "raw θ mod π + α": return np.c_[th % np.pi, np.exp(la)]
    if kind == "cos/sin 2θ + logα": return np.c_[np.cos(2 * th), np.sin(2 * th), la]
    if kind == "complex α·e^{j2θ}": z = np.exp(la) * np.exp(2j * th); return np.c_[z.real, z.imag] / np.exp(la).mean(1, keepdims=True)
def run(name, data_kind="real"):
    X, y, meta, freqs = load(name); meta = meta.assign(exp=meta.exp.astype(str))
    exps = meta.exp.to_numpy(); pair = np.array(["-".join(map(str, sorted(p))) for p in zip(meta.label_a, meta.label_b)])
    rows = []
    for cal in ([False, True] if data_kind == "real" else [False]):
        cache = {}
        for kind in ["raw θ mod π + α", "cos/sin 2θ + logα", "complex α·e^{j2θ}"]:
            for mn, mk in MODELS.items():
                p = np.full(len(y), np.nan)
                for e in np.unique(exps):
                    te = exps == e; tr = (~te) & ~np.isin(pair, pair[te])
                    if cal and e not in cache: cache[e] = tag_gains([x for x in G.exp.unique() if x != e], "self")
                    Xf = feats(X, meta, freqs, cache.get(e) if cal else None, kind)
                    p[te] = mk().fit(Xf[tr], y[tr]).predict(Xf[te])
                rows.append(dict(cal="tag-gain cal" if cal else "-", features=kind, model=mn, MAE=np.mean(np.abs(p - y)),
                                 R2=1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)))
    df = pd.DataFrame(rows); df["v"] = [f"{a:.1f}/{b:.2f}" for a, b in zip(df.MAE, df.R2)]
    print(name, "MAE/R²"); print(df.pivot_table(index=["cal", "features"], columns="model", values="v", aggfunc="first").to_string())
for a in sys.argv[1:]:
    run(a, "real" if "real" in a else "sim")
