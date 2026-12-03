"""Real vs sim agreement per excess-delay gate. z(f) = α̂ e^{j2θ̂}; least-squares delay transform (non-uniform freqs),
gate around the strongest (LOS) peak, compare gated profiles per link: |complex corr| and energy ratio real/sim."""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
C = Path(__file__).resolve().parent / "cache"
df = pd.read_pickle(C / "gap_df_improvedv3.pkl")
sim_run = sys.argv[1] if len(sys.argv) > 1 else None
f = np.sort(df.freq.unique()).astype(float) * 1e6
tau = np.arange(-40, 80.01, 0.5) * 1e-9
win = np.hanning(len(f) + 2)[1:-1]
E = np.exp(2j * np.pi * np.outer(f - f.mean(), tau))        # (F, T)
def profile(z):
    return (np.conj(E).T @ (z * win)) / len(f)
gates = {"0-3 ns (local)": (0, 3), "3-8 ns (walls <~1 m)": (3, 8), "8-15 ns (walls 1-2 m)": (8, 15), "15-30 ns": (15, 30)}
TILE = 45.72
rows = []
for (e, t1, t2), g in df.groupby(["exp", "T1", "T2"]):
    if len(g) != len(f): continue
    g = g.sort_values("freq")
    l1, l2 = int(g.lab1.iloc[0]), int(g.lab2.iloc[0]); (c1, r1), (c2, r2) = divmod(l1 - 1, 8), divmod(l2 - 1, 8)
    d = TILE * np.hypot(c1 - c2, r1 - r2)
    if d > 200: continue
    zr = g.a_r.to_numpy() * np.exp(2j * g.th_r.to_numpy()); zs = g.a_s.to_numpy() * np.exp(2j * g.th_s.to_numpy())
    pr, ps = profile(zr), profile(zs)
    k0r, k0s = np.argmax(np.abs(pr)), np.argmax(np.abs(ps))
    rec = dict(d=d)
    for name, (lo, hi) in gates.items():
        mr = (tau - tau[k0r] >= lo * 1e-9) & (tau - tau[k0r] < hi * 1e-9)
        ms = (tau - tau[k0s] >= lo * 1e-9) & (tau - tau[k0s] < hi * 1e-9)
        n = min(mr.sum(), ms.sum()); a, b = pr[mr][:n] / np.abs(pr[k0r]), ps[ms][:n] / np.abs(ps[k0s])
        rec[name + " corr"] = np.abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
        rec[name + " E real/sim"] = np.sum(np.abs(a) ** 2) / np.sum(np.abs(b) ** 2)
        # null: real profile vs a random other link's sim profile -> chance level of |corr|
    rows.append(rec)
R = pd.DataFrame(rows)
# chance level: shuffle sim profiles across links
pd.set_option("display.width", 250)
print(R.median().round(3).to_string())
