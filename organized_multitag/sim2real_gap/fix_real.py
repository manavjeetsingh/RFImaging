"""Real-data fixes under LOO-dedup: per-tag gain calibration (fit on training experiments, all link lengths)."""
import sys, numpy as np, pandas as pd
from audit import load, svr
SP = str(__import__('pathlib').Path(__file__).resolve().parent / 'cache') + '/'
G = pd.read_pickle(SP + "gap_df_improvedv3.pkl")       # per (exp,T1,T2,freq): th_r, a_r, th_s, a_s, lab1, lab2
G["exp"] = G.exp.astype(str)
c1, r1 = np.divmod(G.lab1.astype(int) - 1, 8); c2, r2 = np.divmod(G.lab2.astype(int) - 1, 8)
G["shape"] = [f"{a},{b}" for a, b in zip(np.abs(c1 - c2), np.abs(r1 - r2))]
G["la"] = np.log(G.a_r)
TAGS = sorted(set(G.T1) | set(G.T2)); TI = {t: i for i, t in enumerate(TAGS)}

def tag_gains(train_exps, ref="self"):
    """per-tag, per-freq log-gain g[tag][f]: la = h_shape(f) + g_T1(f) + g_T2(f) (self) or la - la_sim = c(f) + g_T1 + g_T2 (sim)."""
    sub = G[G.exp.isin(train_exps)]
    gains = {}
    for f, s in sub.groupby("freq"):
        shapes = sorted(s["shape"].unique()); si = {k: i for i, k in enumerate(shapes)}
        n = len(s); A = np.zeros((n, len(TAGS) + (len(shapes) if ref == "self" else 1)))
        A[np.arange(n), s.T1.map(TI)] += 1; A[np.arange(n), s.T2.map(TI)] += 1
        if ref == "self": A[np.arange(n), len(TAGS) + s["shape"].map(si).to_numpy()] = 1; y = s.la.to_numpy()
        else: A[:, -1] = 1; y = (s.la - np.log(s.a_s)).to_numpy()
        # gauge: sum of tag gains = 0 (ridge-ish)
        A2 = np.vstack([A, np.r_[np.ones(len(TAGS)), np.zeros(A.shape[1] - len(TAGS))] * 10]); y2 = np.r_[y, 0]
        w = np.linalg.lstsq(A2, y2, rcond=None)[0]
        gains[f] = w[:len(TAGS)]
    return gains

def feature_sets(X, meta, freqs, gains):
    n = len(freqs); th, al = X[:, :n], X[:, n:]
    la = np.log(al)
    if gains is not None:
        corr = np.array([[gains[f][TI[a]] + gains[f][TI[b]] for f in freqs] for a, b in zip(meta.T1, meta.T2)])
        la = la - corr
    fc = freqs - freqs.mean(); A = np.c_[fc, np.ones(n)]
    pth = np.linalg.lstsq(A, th.T, rcond=None)[0].T; pla = np.linalg.lstsq(A, la.T, rcond=None)[0].T
    return {"raw θ mod π + α": np.c_[th % np.pi, np.exp(la)],
            "raw θ mod π + logα": np.c_[th % np.pi, la],
            "logα per freq": la,
            "slope + α level/slope": np.c_[pth[:, :1], pla],
            "summary + ripples": np.c_[pth[:, :1], pla, th - pth @ A.T, la - pla @ A.T]}

def run(name, ref):
    X, y, meta, freqs = load(name)
    meta = meta.assign(exp=meta.exp.astype(str))
    exps = meta.exp.to_numpy(); pair = np.array(["-".join(map(str, sorted(p))) for p in zip(meta.label_a, meta.label_b)])
    preds = {}
    for e in np.unique(exps):
        te = exps == e; tr = (~te) & ~np.isin(pair, pair[te])
        gains = None if ref == "none" else tag_gains([x for x in G.exp.unique() if x != e], ref)
        for k, Xf in feature_sets(X, meta, freqs, gains).items():
            p = preds.setdefault(k, np.full(len(y), np.nan))
            p[te] = svr().fit(Xf[tr], y[tr]).predict(Xf[te])
    return {k: (np.mean(np.abs(p - y)), 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)) for k, p in preds.items()}

if __name__ == "__main__":
    for name in sys.argv[1:]:
        res = {ref: run(name, ref) for ref in ["none", "self", "sim"]}
        df = pd.DataFrame({ref: {k: f"{m:.1f} / {r:.2f}" for k, (m, r) in v.items()} for ref, v in res.items()})
        print(name, "  MAE / R²  (tag-gain calibration: none | self-consistent | sim-referenced)"); print(df.to_string())
