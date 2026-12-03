"""Do intermediate tags on the LOS path (invisible in the sim) explain the real−sim amplitude/phase gap?
Per link: n_block = other tags of the same experiment lying on the Tx–Rx segment (collinear, between ends),
n_fres = other tags within the first Fresnel zone (radius sqrt(λ d1 d2 / d) at 915 MHz)."""
import numpy as np, pandas as pd
d = pd.read_pickle("cache/gap_df_improvedv3.pkl")
TILE, LAM = 0.4572, 3e8 / 915e6
xy = lambda n: np.array([((n - 1) // 8) * TILE, ((n - 1) % 8) * TILE])

rows = []
for (e, t1, t2), g in d.groupby(["exp", "T1", "T2"]):
    labs = set(d[d.exp == e].lab1) | set(d[d.exp == e].lab2)
    a, b = xy(g.lab1.iat[0]), xy(g.lab2.iat[0]); L = np.linalg.norm(b - a); u = (b - a) / L
    nb = nf = 0
    for n in labs - {g.lab1.iat[0], g.lab2.iat[0]}:
        p = xy(n) - a; s = p @ u; perp = abs(p[0] * u[1] - p[1] * u[0])
        if 0 < s < L:
            nb += perp < 0.05
            nf += perp < np.sqrt(LAM * s * (L - s) / L)
    f = g.freq.to_numpy(); lr = np.log(g.a_r.to_numpy()); ls = np.log(g.a_s.to_numpy())
    rip = lambda y: np.std(y - np.polyval(np.polyfit(f, y, 1), f))
    rows.append(dict(exp=e, T1=t1, T2=t2, len=L, nb=nb, nf=nf, Lmean=g.L.mean(),
                     rip_r=rip(lr), rip_s=rip(ls), la_r=lr.mean(), la_s=ls.mean()))
k = pd.DataFrame(rows)
k = k[(k.len > 0.4) & (k.len < 2.1)]
print(f"{len(k)} links (0.4–2.1 m)\n")
print("mean log(alpha_real/alpha_sim), ripple (detrended log-α sd) by # tags ON the path:")
print(k.groupby("nb").agg(n=("len", "size"), len=("len", "mean"), L=("Lmean", "mean"),
                          rip_real=("rip_r", "median"), rip_sim=("rip_s", "median")).round(3))

# regression with per-tag gain dummies and smooth length term: Lmean ~ tags + log len + nb
tags = sorted(set(k.T1) | set(k.T2)); ti = {t: i for i, t in enumerate(tags)}
def fit(cols):
    A = np.zeros((len(k), len(tags))); A[np.arange(len(k)), k.T1.map(ti)] += 1; A[np.arange(len(k)), k.T2.map(ti)] += 1
    X = np.column_stack([A, np.log(k.len), np.log(k.len) ** 2] + [k[c] for c in cols])
    w, *_ = np.linalg.lstsq(X, k.Lmean, rcond=None)
    r = k.Lmean - X @ w
    return w[-len(cols):] if cols else None, 1 - r.var() / k.Lmean.var()
for cols in ([], ["nb"], ["nf"]):
    w, r2 = fit(cols)
    print(f"Lmean ~ tag gains + len {('+ ' + '+'.join(cols)) if cols else '':8s}: R² {r2:.3f}" +
          (f"  coef {w[0]:+.3f} (= {20 / np.log(10) * w[0]:+.2f} dB per tag)" if cols else ""))
# same-length comparison: 0.91 m links (dc=2 row / dr=2 col, 1 blocker) vs 1.02 m diagonals (no blocker)
for lo, hi in ((0.85, 1.05), (1.25, 1.5)):
    s = k[(k.len > lo) & (k.len < hi)]
    print(f"len {lo}-{hi} m:", s.groupby("nb").agg(n=("len", "size"), len=("len", "mean"), L=("Lmean", "mean"),
          rip_real=("rip_r", "median"), rip_sim=("rip_s", "median")).round(3).to_dict("index"))
