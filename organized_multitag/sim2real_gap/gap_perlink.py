import numpy as np, pandas as pd, sys
S = str(__import__('pathlib').Path(__file__).resolve().parent / 'cache') + '/'
df = pd.read_pickle(S + "gap_df_improvedv3.pkl")
TILE = 45.72
def cr(lab):
    return np.divmod(lab.astype(int) - 1, 8)
c1, r1 = cr(df.lab1); c2, r2 = cr(df.lab2)
df["d_cm"] = TILE * np.hypot(c1 - c2, r1 - r2)
def circ_sd(x):
    R = np.abs(np.mean(np.exp(2j*np.radians(x)))); return np.degrees(np.sqrt(-2*np.log(R))/2)
rows = []
for k, g in df.groupby(["exp", "T1", "T2"]):
    g = g.sort_values("freq"); f = g.freq.to_numpy(float)
    D = np.degrees(np.unwrap(2*np.radians(g.D.to_numpy()))/2)
    p = np.polyfit(f - 885, D, 1); res = D - np.polyval(p, f - 885)
    # also: ripple of real and sim each, and their correlation
    def det(th):
        u = np.unwrap(2*th)/2; return np.degrees(u - np.polyval(np.polyfit(f, u, 1), f))
    rr, rs = det(g.th_r.to_numpy()), det(g.th_s.to_numpy())
    lr = np.log(g.a_r.to_numpy()); ls = np.log(g.a_s.to_numpy())
    lr, ls = lr - np.polyval(np.polyfit(f, lr, 1), f), ls - np.polyval(np.polyfit(f, ls, 1), f)
    rows.append(dict(exp=k[0], d_cm=g.d_cm.iloc[0], off=((p[1]+90)%180)-90, slope=p[0], resid=res.std(),
                     rip_r=rr.std(), rip_s=rs.std(), corr_ph=np.corrcoef(rr, rs)[0,1],
                     arip_r=lr.std(), arip_s=ls.std(), corr_la=np.corrcoef(lr, ls)[0,1],
                     lvl=np.mean(np.log(g.a_r) - np.log(g.a_s))))
L = pd.DataFrame(rows); L["d_bin"] = (L.d_cm/TILE).round(1)
pd.set_option("display.width", 250)
agg = L[L.d_cm < 200].groupby("d_bin").agg(n=("off","size"), off_sd=("off", lambda x: circ_sd(x)), slope_sd=("slope","std"),
       resid=("resid","median"), rip_r=("rip_r","median"), rip_s=("rip_s","median"), corr_ph=("corr_ph","median"),
       arip_r=("arip_r","median"), arip_s=("arip_s","median"), corr_la=("corr_la","median"), lvl_sd=("lvl","std"))
print(agg.round(3))
print("\nall <200cm: per-link offset circ sd %.1f deg; slope sd %.3f deg/MHz (=%.1f deg over 220MHz); resid median %.1f deg" %
      (circ_sd(L[L.d_cm<200].off), L[L.d_cm<200].slope.std(), 220*L[L.d_cm<200].slope.std(), L[L.d_cm<200].resid.median()))
L.to_pickle(S + "gap_perlink.pkl")
