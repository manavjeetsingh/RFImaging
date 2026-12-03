import sys, pickle, numpy as np, pandas as pd
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.neighbors import KNeighborsRegressor
SP = str(__import__('pathlib').Path(__file__).resolve().parent / 'cache') + '/'

def load(name):
    d = pickle.load(open(SP + name, "rb")); return d["X"], d["y"], d["meta"], d["freqs"].astype(float)

def feats(X, f, rng=None, phase_offset=False):
    n = len(f); th, al = X[:, :n].copy(), X[:, n:]
    if phase_offset:
        th = th + rng.uniform(0, np.pi, size=(len(th), 1))
    la = np.log(al)
    fc = f - f.mean()
    A = np.c_[fc, np.ones(n)]
    pth = np.linalg.lstsq(A, th.T, rcond=None)[0].T          # slope, intercept
    pla = np.linalg.lstsq(A, la.T, rcond=None)[0].T
    rth = th - pth @ A.T; rla = la - pla @ A.T
    wr = th % np.pi
    return {
        "raw θ mod π + α (current)": np.c_[wr, al],
        "θ ripple + logα ripple + slope + level": np.c_[rth, rla, pth[:, :1], pla],
        "θ ripple + logα ripple": np.c_[rth, rla],
        "θ ripple only": rth,
        "logα ripple only": rla,
        "slope + α level/slope (3)": np.c_[pth[:, :1], pla],
        "logα per freq": la,
        "abs phase (intercept) only": np.c_[np.cos(2 * pth[:, 1]), np.sin(2 * pth[:, 1])],
    }

def svr():
    return TransformedTargetRegressor(make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.05, gamma="scale")), transformer=StandardScaler())

def loo(Xf, y, meta, model=svr):
    exp = meta.exp.astype(str).to_numpy()
    pair = np.array(["-".join(map(str, sorted(p))) for p in zip(meta.label_a, meta.label_b)])
    p = np.full(len(y), np.nan); pm = np.full(len(y), np.nan)
    for e in np.unique(exp):
        te = exp == e; tr = (~te) & ~np.isin(pair, pair[te])
        m = model().fit(Xf[tr], y[tr]); p[te] = m.predict(Xf[te]); pm[te] = y[tr].mean()
    mae = np.mean(np.abs(p - y)); base = np.mean(np.abs(pm - y))
    r2 = 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)
    return mae, base, r2

if __name__ == "__main__":
    rows = []
    for name in sys.argv[1:]:
        X, y, meta, f = load(name)
        rng = np.random.default_rng(0)
        for fs, Xf in feats(X, f).items():
            mae, base, r2 = loo(Xf, y, meta); rows.append(dict(data=name.replace("audit_", "").replace(".pkl", ""), features=fs, MAE=mae, mean_base=base, R2=r2))
        Xf = feats(X, f, rng, True)["raw θ mod π + α (current)"]
        mae, base, r2 = loo(Xf, y, meta); rows.append(dict(data=name.replace("audit_", "").replace(".pkl", ""), features="raw θ+α, random per-link phase offset", MAE=mae, mean_base=base, R2=r2))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.pivot(index="features", columns="data", values="MAE").round(1).to_string())
    print(df.pivot(index="features", columns="data", values="R2").round(2).to_string())
    print(df.groupby("data").mean_base.first().round(1))
