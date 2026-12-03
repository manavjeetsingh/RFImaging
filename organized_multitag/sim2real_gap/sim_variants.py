"""Post-process a roomsweepTagDatagen run (no ray tracing) with physics the sim leaves out, then write real-format CSVs:

  --rho R          neighbour-tag coupling: every idle tag n re-radiates, h(a->b) += R * sum_n h(a->n) h(n->b)
  --jitter-cm S    each tag's position is off by N(0, S) cm along each path it is on (placement error); applied as a
                   phase/delay on every channel touching it (2nd-order paths included)
  --tag-gain-db    per-tag gain sd (dB) applied to each tag's backscatter (gains ~ real fit, Tag2 -5 dB)
usage: sim_variants.py RUN_DIR OUT_DIR [--rho 1] [--jitter-cm 0] [--seed 0] [--exps 1-17] [--all-exciters]"""
import argparse, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.home() / "T2TSionnaSim" / "datagen_realistic"))
import roomsweepTagDatagen as gen  # noqa
C0 = 299792458.0

def full_matrix(h_link, pairs, n):
    H = np.zeros((n, n, h_link.shape[-1]), complex)
    H[pairs[:, 0], pairs[:, 1]] = h_link[:, 0]; H[pairs[:, 1], pairs[:, 0]] = h_link[:, 1]
    return H

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--rho", type=complex, default=0); ap.add_argument("--jitter-cm", type=float, default=0)
    ap.add_argument("--tag-gain-db", type=float, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all-exciters", action="store_true")
    a = ap.parse_args()
    cfg = pickle.load(open(a.run / "run_config.pkl", "rb"))
    rng = np.random.default_rng(a.seed)
    gain_db = {t: rng.normal(0, a.tag_gain_db) for t in range(1, 40)}
    for pkl in sorted(a.run.glob("sim_*.pkl")):
        s = pickle.load(open(pkl, "rb")); n = len(s["tag_numbers"]); f = s["freqs_hz"]; pairs = s["pairs"]
        H = full_matrix(s["h_link"], pairs, n)
        if a.jitter_cm:
            # per-tag radial placement error per experiment, projected: model as an extra path length per (tag, partner)
            dl = rng.normal(0, a.jitter_cm / 100, (n, n)); dl = dl + dl.T
            H = H * np.exp(-2j * np.pi * f[None, None, :] * dl[..., None] / C0)
        if a.rho:
            H2 = H.copy()
            for nb in range(n):
                term = a.rho * H[:, nb, None, :] * H[None, nb, :, :]          # a->nb->b
                term[nb, :] = 0; term[:, nb] = 0
                H2 += term
            np.einsum("iif->if", H2)[:] = 0
            H = H2
        if a.tag_gain_db:
            g = np.array([10 ** (gain_db[t] / 20) for t in s["tag_numbers"]])
            H = H * g[:, None, None]                                          # Tx tag's backscatter gain (row = tx)
        h_link = np.stack([H[pairs[:, 0], pairs[:, 1]], H[pairs[:, 1], pairs[:, 0]]], axis=1)
        th, V, b = gen.estimate(s["h_exc"], h_link, pairs, s["tag_cal"], cfg["CAL_AMP_DB"], cfg["CAL_PHASE_RAD"],
                                cfg["EXCITER_POWER_DBM"], "linear")
        s2 = {**s, "theta_deg": th, "V": V, "beta": b}
        for e in (range(s["h_exc"].shape[0]) if a.all_exciters else [0]):
            d = a.out / str(s["exp"]); d.mkdir(parents=True, exist_ok=True)
            gen.write_real_csv(d / f"sim_roomsweep_{s['exp']}_exc{e}.csv", s2, e)
    print("wrote", a.out)

if __name__ == "__main__":
    main()
