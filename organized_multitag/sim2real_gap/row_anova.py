"""Row signal vs within-row nuisance for links parallel to the Row-1 wall (d_row = 0), per shape. Uses gap_df (real v3 + sim v2)."""
import numpy as np, pandas as pd
from fix_real import G, tag_gains
gains = tag_gains(list(G.exp.unique()), "self")
TI = {t: i for i, t in enumerate(sorted(set(G.T1) | set(G.T2)))}
G["la_cal"] = G.la - [gains[f][TI[a]] + gains[f][TI[b]] for f, a, b in zip(G.freq, G.T1, G.T2)]
c1, r1 = np.divmod(G.lab1.astype(int) - 1, 8); c2, r2 = np.divmod(G.lab2.astype(int) - 1, 8)
G["dc"], G["dr"], G["row"] = np.abs(c1 - c2), r1 - r2, r1
def summarize(g, th, la):
    g = g.sort_values("freq"); f = g.freq.to_numpy(float)
    u = np.unwrap(2 * g[th].to_numpy()) / 2; l = g[la].to_numpy()
    return np.r_[np.degrees(np.polyfit(f, u, 1)[0]), np.mean(l), np.polyfit(f, l, 1)[0] * 100,
                 np.degrees(u - np.polyval(np.polyfit(f, u, 1), f)) / 20, l - np.polyval(np.polyfit(f, l, 1), f)]
G["la_s"] = np.log(G.a_s)
sel = G[(G.dr == 0) & G.dc.isin([1, 2, 3])]
names = ["slope", "level", "aslope", "ripple(θ,α)"]
for dc in [1, 2, 3]:
    out = {}
    for src, th, la in [("sim", "th_s", "la_s"), ("real", "th_r", "la"), ("real gain-cal", "th_r", "la_cal")]:
        rows = []
        for (e, t1, t2), g in sel[sel.dc == dc].groupby(["exp", "T1", "T2"]):
            rows.append((g.row.iloc[0], summarize(g, th, la)))
        R = np.array([r for r, _ in rows]); F = np.array([v for _, v in rows])
        F = (F - F.mean(0)) / (F.std(0) + 1e-12)
        between = np.array([F[R == r].mean(0) for r in np.unique(R)]).var(0)
        within = np.mean([F[R == r].var(0) for r in np.unique(R)], 0)
        snr = between / within
        out[src] = [snr[0], snr[1], snr[2], np.mean(snr[3:])]
    print(f"links parallel to Row-1, d_col={dc}: between-row / within-row variance (signal-to-nuisance)")
    print(pd.DataFrame(out, index=names).round(2).to_string())
