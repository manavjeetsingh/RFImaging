"""Reference-differential wall distance: each tag configuration (tag pair + relative grid offset; opt-in: array layout
known) is its own instrument. Predict y_test = y_ref + f(F_test - F_ref), averaged over reference occurrences of the
same configuration in training experiments (label pairs of the test link excluded). Per-tag gain, antenna, neighbour
and coupling effects common to the configuration cancel in F_test - F_ref.
f is learnt from real training pairs (real) or from simulated pairs (sim, zero-shot) or set to 0 (ref-only baseline)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/manaj/RFImaging/organized_multitag/roomsweeps_sim_processing")
import roomsweeps_sim_common as S
from audit import load
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
FEATS = sys.argv[1] if len(sys.argv) > 1 else "summary"
rng = np.random.default_rng(0)

def table(name):
    X, y, m, f = load(name); n = len(f)
    th, la = X[:, :n], np.log(X[:, n:]); fc = f - f.mean(); A = np.c_[fc, np.ones(n)]
    pth = np.linalg.lstsq(A, th.T, rcond=None)[0].T; pla = np.linalg.lstsq(A, la.T, rcond=None)[0].T
    F = np.c_[np.degrees(pth[:, :1]), pla[:, 1:], pla[:, :1] * 100]
    if FEATS == "loga": F = np.c_[F, la - la.mean(1, keepdims=True)]
    if FEATS == "full": F = np.c_[F, la - la.mean(1, keepdims=True), np.cos(2 * (th - pth @ A.T)), np.sin(2 * (th - pth @ A.T))]
    ga = np.array([S.label_grid(l) for l in m.label_a]); gb = np.array([S.label_grid(l) for l in m.label_b])
    t1, t2 = m.T1.to_numpy(), m.T2.to_numpy()
    lo = t1 < t2
    pa = np.where(lo[:, None], ga, gb); pb = np.where(lo[:, None], gb, ga)   # positions of min / max tag (label_a <-> T1)
    key = [f"{min(a,b)}-{max(a,b)}:{d[0]},{d[1]}" for a, b, d in zip(t1, t2, pb - pa)]
    pair = ["-".join(map(str, sorted(p))) for p in zip(m.label_a, m.label_b)]
    return pd.DataFrame({"exp": m.exp.astype(str).to_numpy(), "key": key, "pair": pair, "y": y, "wall": m.wall.to_numpy()}), F

def pairs_of(T, F, idx, max_per_key=60):
    """(F_i - F_j, y_i - y_j) for occurrences of the same key in different experiments, label pairs differing."""
    dX, dy = [], []
    sub = T.iloc[idx]
    for k, g in sub.groupby("key"):
        ii = g.index.to_numpy()
        if len(ii) < 2: continue
        a = rng.choice(ii, max_per_key); b = rng.choice(ii, max_per_key)
        ok = (T.exp.to_numpy()[a] != T.exp.to_numpy()[b]) & (T.pair.to_numpy()[a] != T.pair.to_numpy()[b])
        dX.append(F[a[ok]] - F[b[ok]]); dy.append(T.y.to_numpy()[a[ok]] - T.y.to_numpy()[b[ok]])
    return np.vstack(dX), np.concatenate(dy)

def model():
    return ExtraTreesRegressor(300, min_samples_leaf=10, max_features=0.5, random_state=0, n_jobs=8)

def predict(T, F, te, ref, f):
    out = np.full(len(te), np.nan)
    for n, i in enumerate(te):
        r = ref[(T.key.to_numpy()[ref] == T.key.iat[i]) & (T.pair.to_numpy()[ref] != T.pair.iat[i])]
        if len(r) == 0: continue
        d = 0 if f is None else f.predict(F[i] - F[r])
        out[n] = np.mean(T.y.to_numpy()[r] + d)
    return out

Tr, Fr = table("audit_real_improvedv3_w5000.pkl"); Ts, Fs = table("audit_simall_w5000.pkl")
sim_f = {}
def report(tag, y, p, base):
    ok = np.isfinite(p)
    print(f"  {tag:28s} n {ok.sum():4d}  MAE {np.mean(np.abs(p[ok] - y[ok])):5.1f}  corr {np.corrcoef(p[ok], y[ok])[0,1]:5.2f}   "
          f"(mean-of-train MAE {np.mean(np.abs(base - y[ok])):5.1f})")
for cap in [100, 200]:
    for proto in ["LOO", "shift 1-15 -> 16,17"]:
        tests = [[str(e)] for e in range(1, 18)] if proto == "LOO" else [["16", "17"]]
        res = {k: ([], []) for k in ["ref-only (f=0)", "real-trained f", "sim-trained f (zero-shot)"]}
        bases = []
        for te_exps in tests:
            te = np.flatnonzero(Tr.exp.isin(te_exps) & (Tr.y <= cap))
            trn = np.flatnonzero(~Tr.exp.isin(te_exps) & (Tr.exp.astype(int) <= (15 if proto != "LOO" else 99)))
            trn = trn[~np.isin(Tr.pair.to_numpy()[trn], Tr.pair.to_numpy()[te])]
            if len(te) == 0: continue
            dX, dy = pairs_of(Tr, Fr, trn); fr = model().fit(dX, dy)
            sk = tuple(te_exps)
            if sk not in sim_f:
                sidx = np.flatnonzero(~Ts.exp.isin(te_exps)); dXs, dys = pairs_of(Ts, Fs, sidx, 40); sim_f[sk] = model().fit(dXs, dys)
            y = Tr.y.to_numpy()[te]
            for k, f in [("ref-only (f=0)", None), ("real-trained f", fr), ("sim-trained f (zero-shot)", sim_f[sk])]:
                res[k][0].append(y); res[k][1].append(predict(Tr, Fr, te, trn, f))
            bases.append(np.full(len(te), Tr.y.to_numpy()[trn][Tr.y.to_numpy()[trn] <= cap].mean()))
        print(f"features={FEATS} wall<={cap} cm, {proto}:")
        base = np.concatenate(bases)
        for k, (ys, ps) in res.items():
            y, p = np.concatenate(ys), np.concatenate(ps); report(k, y, p, base[np.isfinite(p)])
