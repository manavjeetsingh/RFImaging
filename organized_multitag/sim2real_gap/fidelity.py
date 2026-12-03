"""Twin fidelity of a roomsweepTagDatagen run against real v3, on the 17 real layouts (exciter 0 unless --all-exc).
Per link (<=200 cm): correlation of the detrended θ̂ / log α̂ ripple real vs sim, ripple size ratio real/sim, and the
same for the differential pairs exp16-exp1 and exp17-exp15 (tags/slots/neighbours identical, only location changes).
usage: fidelity.py RUN_DIR [RUN_DIR ...]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path("/home/manaj/RFImaging/organized_multitag")
sys.path.insert(0, str(ROOT / "roomsweeps_processing"))
from roomsweeps_wall_distance import bidirectional  # noqa
C = Path(__file__).resolve().parent / "cache"
import os
real = pd.read_pickle(C / os.environ.get("REAL_PKL", "gap_real_improvedv3.pkl")); real["exp"] = real.exp.astype(str)
labmap = real.drop_duplicates(["exp", "T1", "T2"]).set_index(["exp", "T1", "T2"])[["lab1", "lab2"]]

def per_link(b):
    out = {}
    for (e, t1, t2), g in b.groupby(["exp", "T1", "T2"]):
        z = g.groupby("freq").THETA.apply(lambda t: np.angle(np.mean(np.exp(2j * t))) / 2)
        a = g.groupby("freq").alpha.median()
        out[(e, t1, t2)] = (z.index.to_numpy(float), z.to_numpy(), a.to_numpy())
    return out

def rip(f, th, a):
    u = np.unwrap(2 * th) / 2; la = np.log(a)
    return np.degrees(u - np.polyval(np.polyfit(f, u, 1), f)), la - np.polyval(np.polyfit(f, la, 1), f)

R = per_link(real)

def score(run):
    run = Path(run); sims = []
    for e in range(1, 18):
        csv = run / str(e) / f"sim_roomsweep_{e}_exc0.csv"
        if not csv.exists(): continue
        sims.append(bidirectional(pd.read_csv(csv).assign(**{"Run Exp Num": 0})).assign(exp=str(e)))
    Sm = per_link(pd.concat(sims))
    rows = []
    for k, (f, th, a) in Sm.items():
        if k not in R or k not in labmap.index or len(R[k][0]) != len(f): continue
        l1, l2 = labmap.loc[k]; (c1, r1), (c2, r2) = divmod(int(l1) - 1, 8), divmod(int(l2) - 1, 8)
        d = 45.72 * np.hypot(c1 - c2, r1 - r2)
        if d > 200: continue
        pr, lr = rip(*R[k]); ps, ls = rip(f, th, a)
        rows.append(dict(cp=np.corrcoef(pr, ps)[0, 1], cl=np.corrcoef(lr, ls)[0, 1], rp=pr.std() / ps.std(), rl=lr.std() / ls.std(),
                         lvl=np.mean(np.log(R[k][2])) - np.mean(np.log(a))))
    D = pd.DataFrame(rows)
    drows = []
    for a_, b_ in [("1", "16"), ("15", "17")]:
        for (e, t1, t2) in [k for k in Sm if k[0] == a_]:
            kb = (b_, t1, t2)
            if kb not in Sm or (a_, t1, t2) not in R or kb not in R or len(R[kb][0]) != len(R[(a_, t1, t2)][0]) or len(R[kb][0]) != len(Sm[kb][0]): continue
            fa, tha, aa = Sm[(a_, t1, t2)]; fb, thb, ab = Sm[kb]
            Fr, Tra, Ara = R[(a_, t1, t2)]; _, Trb, Arb = R[kb]
            ds = np.unwrap(2 * (thb - tha)) / 2; dr = np.unwrap(2 * (Trb - Tra)) / 2
            rp = lambda x: x - np.polyval(np.polyfit(fa, x, 1), fa)
            drows.append(dict(cp=np.corrcoef(rp(dr), rp(ds))[0, 1], cl=np.corrcoef(rp(np.log(Arb / Ara)), rp(np.log(ab / aa)))[0, 1],
                              dl_r=np.mean(np.log(Arb / Ara)), dl_s=np.mean(np.log(ab / aa))))
    DD = pd.DataFrame(drows)
    return dict(run=run.name[-40:], links=len(D), ripple_corr_phase=D.cp.median(), ripple_corr_loga=D.cl.median(),
                size_ratio_phase=D.rp.median(), size_ratio_loga=D.rl.median(), level_offset_sd=D.lvl.std(),
                diff_corr_phase=DD.cp.median(), diff_corr_loga=DD.cl.median(), diff_level_corr=np.corrcoef(DD.dl_r, DD.dl_s)[0, 1])

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(pd.DataFrame([score(r) for r in sys.argv[1:]]).round(3).to_string())
