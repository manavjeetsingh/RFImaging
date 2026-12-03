"""Does the real ripple match the sim ripple at some other (mirrored/shifted) place? Uses all 85 sims (exc0, v2)."""
import sys, itertools
import numpy as np, pandas as pd
ROOT = "/home/manaj/RFImaging/organized_multitag"
sys.path.insert(0, ROOT + "/roomsweeps_sim_processing")
import roomsweeps_sim_common as S
S.set_data_version("improvedv2")
SP = str(__import__('pathlib').Path(__file__).resolve().parent / 'cache') + '/'
pos = S.all_positions()
def ripple(f, th, a):
    u = np.unwrap(2*th)/2; ph = u - np.polyval(np.polyfit(f, u, 1), f)
    la = np.log(a); la = la - np.polyval(np.polyfit(f, la, 1), f)
    return ph, la
simr = {}
import os
cache = SP + "sim_ripples_all.pkl"
if os.path.exists(cache):
    simr = pd.read_pickle(cache)
else:
    for exp in pos:
        if not S.has_experiment(exp): continue
        b = S.load_bidir(exp, 0); p = pos[exp]
        for (t1, t2), g in b.groupby(["T1", "T2"]):
            g = g.sort_values("freq"); f = g.freq.to_numpy(float)
            k = tuple(sorted([(int(p.col[t1]), int(p.row[t1])), (int(p.col[t2]), int(p.row[t2]))]))
            simr.setdefault(k, []).append(ripple(f, g.THETA.to_numpy(), g.alpha.to_numpy()))
    simr = {k: (np.mean([v[0] for v in vs], 0), np.mean([v[1] for v in vs], 0)) for k, vs in simr.items()}
    pd.to_pickle(simr, cache)
print("sim link geometries:", len(simr))
R = pd.read_pickle(SP + "gap_ripples.pkl")
real = {}
for _, r in R.iterrows():
    k = tuple(sorted([divmod(r.labs[0]-1, 8), divmod(r.labs[1]-1, 8)]))
    real.setdefault(k, []).append((np.radians(r.pr), r.lr))
real = {k: (np.mean([v[0] for v in vs], 0), np.mean([v[1] for v in vs], 0)) for k, vs in real.items()}
print("real link geometries (<=200cm):", len(real))
def T(fn):
    out = {"ph": [], "la": []}
    for k, (pr, lr) in real.items():
        k2 = tuple(sorted([fn(*k[0]), fn(*k[1])]))
        if k2 in simr:
            ps, ls = simr[k2]
            out["ph"].append(np.corrcoef(pr, ps)[0, 1]); out["la"].append(np.corrcoef(lr, ls)[0, 1])
    return len(out["ph"]), np.median(out["ph"]) if out["ph"] else np.nan, np.median(out["la"]) if out["la"] else np.nan
for name, fn in {"identity": lambda c, r: (c, r), "mirror col": lambda c, r: (16-c, r), "mirror row": lambda c, r: (c, 7-r),
                 "mirror both": lambda c, r: (16-c, 7-r)}.items():
    print(f"{name:12s} n=%d  phase corr %.3f  log-a corr %.3f" % T(fn))
print("shifts (identity orientation):")
best = []
for dc in range(-6, 7):
    for dr in range(-5, 6):
        n, a, b = T(lambda c, r: (c+dc, r+dr))
        if n > 50: best.append((a + b, dc, dr, n, a, b))
for x in sorted(best, reverse=True)[:6]: print("  dc=%d dr=%d n=%d phase %.3f loga %.3f" % x[1:])
