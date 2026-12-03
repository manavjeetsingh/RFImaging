"""Is the per-link ripple tied to absolute location (environment) or to the tag pair + relative geometry (hardware/neighbours)?"""
import numpy as np, pandas as pd, itertools
S = str(__import__('pathlib').Path(__file__).resolve().parent / 'cache') + '/'
df = pd.read_pickle(S + "gap_df_improvedv3.pkl")
f_all = np.sort(df.freq.unique()).astype(float)
def ripple(g, col_th, col_a):
    g = g.sort_values("freq"); f = g.freq.to_numpy(float)
    u = np.unwrap(2*g[col_th].to_numpy())/2
    ph = np.degrees(u - np.polyval(np.polyfit(f, u, 1), f))
    la = np.log(g[col_a].to_numpy()); la = la - np.polyval(np.polyfit(f, la, 1), f)
    return ph, la
recs = []
for (e, t1, t2), g in df.groupby(["exp", "T1", "T2"]):
    if len(g) != len(f_all): continue
    l1, l2 = int(g.lab1.iloc[0]), int(g.lab2.iloc[0])
    (c1, r1), (c2, r2) = divmod(l1-1, 8), divmod(l2-1, 8)
    if np.hypot(c1-c2, r1-r2) * 45.72 > 200: continue
    # canonical orientation: order by label
    if l1 > l2: (l1, c1, r1, t1), (l2, c2, r2, t2) = (l2, c2, r2, t2), (l1, c1, r1, t1)
    pr, lr = ripple(g, "th_r", "a_r"); ps, ls = ripple(g, "th_s", "a_s")
    recs.append(dict(exp=e, labs=(l1, l2), tags=(t1, t2), rel=(c2-c1, r2-r1), pr=pr, lr=lr, ps=ps, ls=ls))
R = pd.DataFrame(recs)
print("links:", len(R), " distinct label pairs:", R.labs.nunique(), " distinct (tag pair, rel):", R.groupby(["tags","rel"]).ngroups)
def pair_corr(groupcol, extra=None):
    out = {"pr": [], "lr": [], "ps": [], "ls": []}
    for _, g in R.groupby(groupcol):
        if len(g) < 2: continue
        for i, j in itertools.combinations(range(len(g)), 2):
            a, b = g.iloc[i], g.iloc[j]
            if extra and not extra(a, b): continue
            for k in out: out[k].append(np.corrcoef(a[k], b[k])[0, 1])
    return {k: (np.median(v) if v else np.nan, len(v)) for k, v in out.items()}
print("\nsame label pair, different experiments  (median corr of ripple; real phase, real log-a, sim phase, sim log-a):")
print(pair_corr("labs"))
R["key"] = list(zip(R.tags, R.rel))
print("\nsame tag pair & same relative displacement, DIFFERENT label pair (different place in room):")
print(pair_corr("key", extra=lambda a, b: a.labs != b.labs))
R["relkey"] = R.rel
print("\nsame relative displacement, different tags, different place (baseline):")
rng = np.random.default_rng(0)
sub = R.groupby("relkey", group_keys=False).apply(lambda g: g.sample(min(len(g), 40), random_state=0))
R0 = R; R = sub
print(pair_corr("relkey", extra=lambda a, b: a.labs != b.labs and a.tags != b.tags))
R = R0
R.to_pickle(S + "gap_ripples.pkl")
