"""Blind modulation-state calibration ("v4"): re-estimate each Tx tag's effective 6-state constellation per frequency from
the data instead of trusting the board-level VNA S11, then recompute unidirectional θ̂ / β̂.

Per (Tx tag, frequency), pooling every row (all Rx, runs, experiments; no targets used):
  A      = channel amplitudes minus their row mean (V removed), rows x 6
  B      = top-2 right singular vectors of A (the data's state subspace; real data is 99.8% rank 2)
  P      = A B (2-D coordinates of every row)
  shape  : Tyler M-estimator of P's scatter; whitening it removes the anti-conformal (ellipse) distortion, assuming the
           true complex coefficient's phase is uniformly spread over links (it is: hundreds of links per tag/freq)
  frame  : orthogonal Procrustes (rotation or reflection: the SVD basis orientation is arbitrary) + scale onto the VNA-model coordinates, so θ̂ keeps the VNA frame
           (same per-tag/frequency offset convention as before) and β̂ its scale
Writes cache/v4_uni.pkl with Rx, Tx, Frequency (MHz), Run Exp Num, exp, Unidirectional Phase (deg) / V / beta (v4) and the v2 values."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
PC = Path("/home/manaj/RFImaging/organized_multitag/phase_calc_improvements"); sys.path.insert(0, str(PC))
import reprocess_improvedv2 as v2, phase_calc_original as pco
cfg = v2.load_hw_config_v2(v2.VNA_DATA_PATH, v2.PV_DATA_PATH); MAC = pco.load_tag_mac_mapping(v2.MAC_TAG_FILE)
CH = [1, 3, 4, 6, 7, 8]; PCOLS = [f"Channel_{k}_p70" for k in CH]
C = Path(__file__).resolve().parent / "cache"

def load_all():
    out = []
    for e in range(1, 18):
        f = glob.glob(f"/home/manaj/RFImaging/organized_multitag/roomsweeps_data/{e}/*_improvedv2.csv")[0]
        d = pd.read_csv(f, usecols=["Rx", "Tx", "Frequency (MHz)", "Run Exp Num", "Unidirectional Phase (deg)", "Unidirectional V",
                                    "Unidirectional beta"] + PCOLS)
        out.append(d.assign(exp=str(e)))
    return pd.concat(out, ignore_index=True).dropna(subset=PCOLS).reset_index(drop=True)

def amplitudes(df):
    amp = np.full((len(df), 6), np.nan)
    for (rx, f), idx in df.groupby(["Rx", "Frequency (MHz)"]).groups.items():
        p = cfg["pv"][MAC[rx]][f * 1e6]["polynomial"]
        dbm = np.polyval(p, np.log(df.loc[idx, PCOLS].to_numpy(float)))
        amp[idx] = np.sqrt(10 ** ((dbm - 30) / 10) * 1e6 * 100)
    return amp

def vna_basis(tx, f):
    h = []
    for ch in CH:
        s = cfg["s11"][MAC[tx]][ch]; p = np.interp(f * 1e6, s["freq"], np.unwrap(s["phase"])); a = np.interp(f * 1e6, s["freq"], s["amp"])
        h.append([a * np.cos(p), a * np.sin(p)])
    return np.array(h)

def tyler(P, it=50):
    S = np.cov(P.T)
    for _ in range(it):
        w = 1 / np.maximum(np.einsum("ij,jk,ik->i", P, np.linalg.inv(S), P), 1e-12)
        S = (P * w[:, None]).T @ P / len(P) * 2; S /= np.sqrt(np.linalg.det(S))
    return S

def calibrate(df, amp, fit_mask=None):
    th = np.full(len(df), np.nan); be = np.full(len(df), np.nan); stats = []
    fit_mask = np.ones(len(df), bool) if fit_mask is None else fit_mask
    for (tx, f), idx in df.groupby(["Tx", "Frequency (MHz)"]).groups.items():
        idx = np.asarray(idx); A = amp[idx] - amp[idx].mean(1, keepdims=True)
        ok = np.isfinite(A).all(1) & (np.linalg.norm(np.nan_to_num(A), axis=1) > 0)
        A = np.where(ok[:, None], A, 0.0)
        Hv = vna_basis(tx, f); Hc = Hv - Hv.mean(0)
        Xv = np.linalg.lstsq(Hc, A.T, rcond=None)[0].T                    # VNA-model coordinates (= v2 x1, x2)
        fm = fit_mask[idx] & ok
        B = np.linalg.svd(A[fm], full_matrices=False)[2][:2].T
        P = A @ B
        S = tyler(P[fm]); ev, evec = np.linalg.eigh(S); W = evec @ np.diag(ev ** -0.5) @ evec.T
        Pw = P @ W
        # rotation + scale onto VNA coordinates (Procrustes, det +1)
        U, s, Vt = np.linalg.svd(Pw[fm].T @ Xv[fm]); R = U @ Vt
        Z = Pw @ R; k = np.sum(Z[fm] * Xv[fm]) / np.sum(Z[fm] ** 2); Z *= k
        th[idx] = np.where(ok, np.degrees(np.arctan2(Z[:, 1], Z[:, 0])), np.nan); be[idx] = np.where(ok, np.hypot(Z[:, 0], Z[:, 1]), np.nan)
        d = np.degrees(np.angle(np.exp(1j * np.radians(th[idx] - np.degrees(np.arctan2(Xv[:, 1], Xv[:, 0]))))))
        stats.append(dict(tx=tx, f=f, anis=np.sqrt(ev.max() / ev.min()), dtheta_sd=np.std(d)))
    return th, be, pd.DataFrame(stats)

if __name__ == "__main__":
    df = load_all(); print(len(df), "rows")
    amp = amplitudes(df)
    th, be, st = calibrate(df, amp)
    print("Tyler anisotropy (axis ratio) median %.2f; |θ̂ v4 - v2| sd median %.1f deg" % (st.anis.median(), st.dtheta_sd.median()))
    print(st.groupby("tx")[["anis", "dtheta_sd"]].median().round(2).T.to_string())
    out = df[["Rx", "Tx", "Frequency (MHz)", "Run Exp Num", "exp"]].copy()
    out["Unidirectional Phase (deg)"] = th; out["Unidirectional beta"] = be; out["Unidirectional V"] = df["Unidirectional V"]
    out["theta_v2"] = df["Unidirectional Phase (deg)"]; out["beta_v2"] = df["Unidirectional beta"]
    out.to_pickle(C / "v4_uni.pkl"); print("wrote", C / "v4_uni.pkl")
