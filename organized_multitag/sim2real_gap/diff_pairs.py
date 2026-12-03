"""Differential test: same tags, same block slots, same columns, block moved in rows (exp16 vs exp1, exp17 vs exp15).
Tag hardware, antenna and neighbour layout cancel in the difference; only location changes. Does real Δ match sim Δ?"""
import numpy as np, pandas as pd
from pathlib import Path
C = Path(__file__).resolve().parent / "cache"
df = pd.read_pickle(C / "gap_df_improvedv3.pkl"); df["exp"] = df.exp.astype(str)
def per_link(e):
    d = df[df.exp == e].sort_values("freq")
    return {(t1, t2): g for (t1, t2), g in d.groupby(["T1", "T2"])}
def ripple(x, f):
    return x - np.polyval(np.polyfit(f, x, 1), f)
rows = []
for a, b in [("1", "16"), ("15", "17")]:
    A, B = per_link(a), per_link(b)
    for k in A.keys() & B.keys():
        ga, gb = A[k], B[k]; f = ga.freq.to_numpy(float)
        lab = (int(ga.lab1.iloc[0]), int(ga.lab2.iloc[0])); (c1, r1), (c2, r2) = divmod(lab[0]-1, 8), divmod(lab[1]-1, 8)
        d = 45.72 * np.hypot(c1 - c2, r1 - r2)
        dpr = np.unwrap(2 * (gb.th_r.to_numpy() - ga.th_r.to_numpy())) / 2   # Δ phase real
        dps = np.unwrap(2 * (gb.th_s.to_numpy() - ga.th_s.to_numpy())) / 2
        dlr = np.log(gb.a_r.to_numpy()) - np.log(ga.a_r.to_numpy()); dls = np.log(gb.a_s.to_numpy()) - np.log(ga.a_s.to_numpy())
        rows.append(dict(pair=f"{b}-{a}", d=d, dr=abs(r1-r2), dc=abs(c1-c2),
            corr_ph=np.corrcoef(ripple(dpr, f), ripple(dps, f))[0, 1], corr_la=np.corrcoef(ripple(dlr, f), ripple(dls, f))[0, 1],
            sd_ph_r=np.degrees(ripple(dpr, f)).std(), sd_ph_s=np.degrees(ripple(dps, f)).std(),
            sd_la_r=ripple(dlr, f).std(), sd_la_s=ripple(dls, f).std(),
            dslope_r=np.degrees(np.polyfit(f, dpr, 1)[0]), dslope_s=np.degrees(np.polyfit(f, dps, 1)[0]),
            dlvl_r=dlr.mean(), dlvl_s=dls.mean()))
R = pd.DataFrame(rows); pd.set_option("display.width", 250)
R["dbin"] = pd.cut(R.d, [0, 70, 100, 150, 200, 500])
print(R.groupby(["pair", "dbin"], observed=True)[["corr_ph", "corr_la", "sd_ph_r", "sd_ph_s", "sd_la_r", "sd_la_s"]].median().round(2))
print("\nall links <=200cm:")
s = R[R.d <= 200]
print(s[["corr_ph", "corr_la"]].median().round(3).to_dict(), " n", len(s))
print("corr over links of Δslope real vs sim: %.2f ; Δlevel: %.2f" % (np.corrcoef(s.dslope_r, s.dslope_s)[0, 1], np.corrcoef(s.dlvl_r, s.dlvl_s)[0, 1]))
R.to_pickle(C / "diff_pairs.pkl")
