"""Decompose real−sim per-link differences: noise vs per-tag hardware response vs everything else."""
import sys
import numpy as np
import pandas as pd

S = str(__import__('pathlib').Path(__file__).resolve().parent / 'cache') + '/'
ver = sys.argv[1] if len(sys.argv) > 1 else "improvedv3"
real = pd.read_pickle(S + f"gap_real_{ver}.pkl")
sim = pd.read_pickle(S + "gap_sim_v2.pkl")
sim0 = sim[sim.run == 0]
key = ["exp", "T1", "T2", "freq"]

# real: circular mean over runs (mod pi), median alpha; run-to-run spread
g = real.groupby(key)
z = g["THETA"].apply(lambda t: np.mean(np.exp(2j * t)))
rr = pd.DataFrame({"th_r": (np.angle(z) / 2) % np.pi, "R": np.abs(z), "a_r": g["alpha"].median(),
                   "la_sd_r": g["alpha"].apply(lambda a: np.std(np.log(a)))})
rr["th_sd_r"] = np.degrees(np.sqrt(-2 * np.log(np.clip(rr.R, 1e-9, 1))) / 2)
ss = sim0.set_index(key)[["THETA", "alpha", "lab1", "lab2"]].rename(columns={"THETA": "th_s", "alpha": "a_s"})
# sim exciter-to-exciter spread (how much does exciter position matter in sim)
gs = sim.groupby(key)
zs = gs["THETA"].apply(lambda t: np.mean(np.exp(2j * t)))
ss["th_sd_exc"] = np.degrees(np.sqrt(-2 * np.log(np.clip(np.abs(zs), 1e-9, 1))) / 2)
ss["la_sd_exc"] = gs["alpha"].apply(lambda a: np.std(np.log(a)))
df = rr.join(ss, how="inner").reset_index()
df["D"] = np.degrees(np.angle(np.exp(2j * (df.th_r - df.th_s))) / 2)     # (-90, 90]
df["L"] = np.log(df.a_r) - np.log(df.a_s)
print(f"links x freqs: {len(df)}, links {df.groupby(['exp','T1','T2']).ngroups}")
print(f"real run-to-run: theta sd median {df.th_sd_r.median():.2f} deg, log-alpha sd median {df.la_sd_r.median():.3f}")
print(f"sim exciter-to-exciter: theta sd median {df.th_sd_exc.median():.2f} deg, log-alpha sd {df.la_sd_exc.median():.3f}")


def circ_sd_deg(d):   # d in degrees, mod 180
    R = np.abs(np.mean(np.exp(2j * np.radians(d))))
    return np.degrees(np.sqrt(-2 * np.log(R)) / 2)


print(f"\nreal−sim  D: circ sd {circ_sd_deg(df.D):.1f} deg   L: sd {df.L.std():.3f}  (mean L {df.L.mean():.3f})")

# per-tag additive model, per frequency: D ≈ c_f + u_T1(f) + u_T2(f);  L ≈ k_f + v_T1(f) + v_T2(f)
tags = sorted(set(df.T1) | set(df.T2))
ti = {t: i for i, t in enumerate(tags)}


def design(sub):
    A = np.zeros((len(sub), len(tags) + 1))
    A[:, -1] = 1
    A[np.arange(len(sub)), sub.T1.map(ti)] += 1
    A[np.arange(len(sub)), sub.T2.map(ti)] += 1
    return A


def fit_complex(sub_tr, sub_te, col):
    """phase: fit in complex domain by iterating linear LS on wrapped residuals (start at 0)."""
    A, Ate = design(sub_tr), design(sub_te)
    y = sub_tr[col].to_numpy()
    if col == "L":
        w = np.linalg.lstsq(A, y, rcond=None)[0]
        return Ate @ w
    w = np.zeros(A.shape[1])
    for _ in range(20):   # Gauss-Newton on wrapped residual
        r = np.degrees(np.angle(np.exp(2j * np.radians(y - A @ w))) / 2)
        w += np.linalg.lstsq(A, r, rcond=None)[0]
    return Ate @ w


exps = sorted(df.exp.unique(), key=int)
for col in ("D", "L"):
    res_in, res_cv = [], []
    for f, sub in df.groupby("freq"):
        p = fit_complex(sub, sub, col)
        res_in.append(sub[col].to_numpy() - p)
        for e in exps:   # leave one experiment out
            tr, te = sub[sub.exp != e], sub[sub.exp == e]
            res_cv.append(te[col].to_numpy() - fit_complex(tr, te, col))
    r_in, r_cv = np.concatenate(res_in), np.concatenate(res_cv)
    if col == "D":
        print(f"D after per-tag(f) model: in-sample circ sd {circ_sd_deg(r_in):.1f}, LOO-exp {circ_sd_deg(r_cv):.1f} deg")
    else:
        print(f"L after per-tag(f) model: in-sample sd {r_in.std():.3f}, LOO-exp {r_cv.std():.3f}")

df.to_pickle(S + f"gap_df_{ver}.pkl")
