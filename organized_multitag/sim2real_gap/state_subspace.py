"""Do the real per-channel amplitudes live in the 2-D subspace the VNA states predict? (per Tx tag and frequency)"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
PC = Path("/home/manaj/RFImaging/organized_multitag/phase_calc_improvements"); sys.path.insert(0, str(PC))
import reprocess_improvedv2 as v2, phase_calc_original as pco, phase_calc_improved as pci
cfg = v2.load_hw_config_v2(v2.VNA_DATA_PATH, v2.PV_DATA_PATH); mac = pco.load_tag_mac_mapping(v2.MAC_TAG_FILE)
CH = [1, 3, 4, 6, 7, 8]
def load(exp):
    f = glob.glob(f"/home/manaj/RFImaging/organized_multitag/roomsweeps_data/{exp}/*_improvedv2.csv")[0]
    return pd.read_csv(f, usecols=["Rx", "Tx", "Frequency (MHz)", "Run Exp Num", "Unidirectional beta", "Unidirectional V"] + [f"Channel_{k}_p70" for k in CH])
def vna_basis(tx_mac, freq):
    h = []
    for ch in CH:
        s = cfg["s11"][tx_mac][ch]; p = np.interp(freq, s["freq"], np.unwrap(s["phase"])); a = np.interp(freq, s["freq"], s["amp"])
        h.append([a * np.cos(p), a * np.sin(p)])
    return np.array(h)
if __name__ == "__main__":
    exps = sys.argv[1:] or ["1"]
    df = pd.concat([load(e) for e in exps], ignore_index=True).dropna()
    rows = []
    for (tx, f), g in df.groupby(["Tx", "Frequency (MHz)"]):
        amp = np.vstack([pci.mv_to_amplitude(g[[f"Channel_{k}_p70" for k in CH]].to_numpy(float)[i], mac[rx], cfg, f * 1e6)
                         for i, rx in enumerate(g.Rx)])
        A = amp - amp.mean(1, keepdims=True)                       # remove V (per row)
        Hv = vna_basis(mac[tx], f * 1e6); Hv = Hv - Hv.mean(0)       # centred VNA basis (6x2)
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        B = Vt[:2].T                                                # data subspace (6x2)
        Q, _ = np.linalg.qr(Hv)
        ang = np.degrees(np.arccos(np.clip(np.linalg.svd(Q.T @ B)[1], -1, 1)))   # principal angles
        # residual of the VNA-model LS fit relative to the modulation size
        X = np.linalg.lstsq(Hv, A.T, rcond=None)[0]; res = A.T - Hv @ X
        rows.append(dict(tx=tx, f=f, n=len(g), rank2_energy=(s[:2] ** 2).sum() / (s ** 2).sum(),
                         angle1=ang[0], angle2=ang[1], vna_resid_rel=np.linalg.norm(res) / np.linalg.norm(Hv @ X)))
    R = pd.DataFrame(rows); pd.set_option("display.width", 200)
    print(R.groupby("tx")[["rank2_energy", "angle1", "angle2", "vna_resid_rel"]].median().round(3).to_string())
    print("\nall:", R[["rank2_energy", "angle1", "angle2", "vna_resid_rel"]].median().round(3).to_dict())
