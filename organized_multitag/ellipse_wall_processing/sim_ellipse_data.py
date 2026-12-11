"""Simulated room sweep (roomsweeps_simulated_data_diffuse0.4_jitter5cm, real_ellipse_data.SIM_DIR) in the form
tag_ellipse_solver.py needs, for ellipse_roomsweeps_sim.ipynb.

The directory holds 85 layouts of a 15-tag block (3 columns × 5 rows of floor tiles) in ExpRoom: the 17 real room-sweep
layouts and 68 more that move the block over the whole floor grid (labels −1 off the real grid). Diffuse scattering 0.4,
every tag moved by N(0, 5 cm) in x, y, z. Per layout: 105 pairs, 22 tones (775–995 MHz), 3 exciters.

Signals → G exactly as real_ellipse_data.sim_twin: tag_ellipse_solver.G_from_signals (envelope → six-state LS → ẑ_a ẑ_b,
mean over the 3 exciters). No hardware delay is removed (the simulator has none).

θ for the distance SVR: the simulator's hardware-estimator unidirectional phase (theta_deg, per exciter, pair,
direction, tone), paired as real_ellipse_data.link_theta does: θ_ab = ((Θ_a + Θ_b)/2) mod π. The 3 exciters stand in
for the 3 runs of the real data.

Ground truth: real_ellipse_data.ground_truth on the (jittered) simulated tag positions and the four ExpRoom walls.
"""
import glob
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import real_ellipse_data as red
import tag_ellipse_solver as tes

SIM_DIR = red.SIM_DIR


def walls_of(cfg):
    W = cfg["WALLS"]
    return {"Row-1 wall": (np.array([0.0, W["y_min"]]), np.array([0.0, 1.0])),
            "Row-8 wall": (np.array([0.0, W["y_max"]]), np.array([0.0, -1.0])),
            "Edge01 wall": (np.array([W["x_min"], 0.0]), np.array([1.0, 0.0])),     # beyond column 16 (−x)
            "Edge02 wall": (np.array([W["x_max"], 0.0]), np.array([-1.0, 0.0]))}    # beyond column 0 (+x)


def load(sim_dir=SIM_DIR):
    """Every layout of the sim directory (cached in .cache/). Returns a dict:
    pairs  DataFrame [exp, source, a, b, direction, n_tiles, col_a, row_a, col_b, row_b] (row i <-> G[i])
    freqs  (F,) Hz;  G  (pairs, F);  pos  {exp: DataFrame tag -> label, x, y, z, x_nom, y_nom}
    walls, tag_height, ceiling  (as real_ellipse_data.ground_truth wants them);  cfg  run_config.pkl
    theta  long DataFrame [exp, a, b, run (= exciter), freq_mhz, theta (rad)]
    Y      (pairs, 2, exciters, 6, F) envelope levels y_m = |A h_rx + γ_m A h_tx h12| [√W]; direction 0: a listens
           while b cycles its states, direction 1: b listens while a cycles
    gamma  (pairs, 2, 6, F) the Tx states γ_m = 1 − Γ_m of each direction;  rx_cal  (pairs, 2) the Rx tag's index into
           cfg["CAL_MACS"] (its PV polynomial)"""
    sim_dir = Path(sim_dir)
    cache = red.CACHE_DIR / f"simload_v2_{sim_dir.name}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    cfg = pickle.load(open(sim_dir / "run_config.pkl", "rb"))
    rows, Gs, pos, th, Ys, gams, rxc = [], [], {}, [], [], [], []
    for f in sorted(glob.glob(str(sim_dir / "sim_*.pkl"))):
        s = pickle.load(open(f, "rb"))
        exp = str(s["exp"])
        t1, t2 = s["pairs"][:, 0], s["pairs"][:, 1]
        cal = lambda t: tes.backscatter_states(cfg["CAL_AMP_DB"][s["tag_cal"][t]], cfg["CAL_PHASE_RAD"][s["tag_cal"][t]])
        freqs = np.asarray(s["freqs_hz"], float)
        sig = {"A": tes.exciter_amplitude(cfg["EXCITER_POWER_DBM"]), "freqs": freqs,
               "h1": s["h_exc"][:, t1].transpose(1, 0, 2), "h2": s["h_exc"][:, t2].transpose(1, 0, 2),
               "h12": s["h_link"][:, 0], "gamma1": cal(t1), "gamma2": cal(t2)}
        Gs.append(tes.G_from_signals(sig))
        h12 = sig["h12"][:, None, :]
        g1, g2 = sig["gamma1"][:, None], sig["gamma2"][:, None]
        Ys.append(np.stack([tes.envelope(sig["A"], sig["h1"], sig["h2"], h12, g2),          # a listens, b's states
                            tes.envelope(sig["A"], sig["h2"], sig["h1"], h12, g1)], axis=1))
        gams.append(np.stack([sig["gamma2"], sig["gamma1"]], axis=1))
        rxc.append(np.stack([s["tag_cal"][t1], s["tag_cal"][t2]], axis=1))
        tags = s["tag_numbers"].astype(int)
        cr = s["col_row"]
        rows.append(pd.DataFrame({"exp": exp, "source": s["source"], "a": tags[t1], "b": tags[t2],
                                  "direction": s["direction"], "n_tiles": s["n_tiles"],
                                  "col_a": cr[t1, 0], "row_a": cr[t1, 1], "col_b": cr[t2, 0], "row_b": cr[t2, 1]}))
        P = s["positions"]
        N = s.get("positions_nominal", P)                                # unjittered sims: positions are nominal
        pos[exp] = pd.DataFrame({"label": s["labels"].astype(int), "x": P[:, 0], "y": P[:, 1], "z": P[:, 2],
                                 "x_nom": N[:, 0], "y_nom": N[:, 1]}, index=pd.Index(tags, name="tag"))
        # θ_ab per exciter and tone (the 2 directions of the pair: a→b and b→a)
        T = np.deg2rad(s["theta_deg"])                                   # (exciters, pairs, 2, F)
        theta = np.mod((T[:, :, 0] + T[:, :, 1]) / 2, np.pi)             # (exciters, pairs, F)
        E, Pn, F = theta.shape
        th.append(pd.DataFrame({"exp": exp, "a": np.tile(np.repeat(tags[t1], F), E), "b": np.tile(np.repeat(tags[t2], F), E),
                                "run": np.repeat(np.arange(E), Pn * F),
                                "freq_mhz": np.tile(np.round(freqs / 1e6).astype(int), E * Pn),
                                "theta": theta.ravel()}))
    out = {"pairs": pd.concat(rows, ignore_index=True), "freqs": freqs, "G": np.concatenate(Gs), "pos": pos,
           "walls": walls_of(cfg), "tag_height": cfg["Z_HEIGHT"] - red.SIM_FLOOR_Z,
           "ceiling": red.SIM_CEILING_Z - red.SIM_FLOOR_Z, "theta": pd.concat(th, ignore_index=True), "cfg": cfg,
           "Y": np.concatenate(Ys), "gamma": np.concatenate(gams), "rx_cal": np.concatenate(rxc)}
    red.CACHE_DIR.mkdir(exist_ok=True)
    pickle.dump(out, open(cache, "wb"))
    return out


def ground_truth(S):
    """real_ellipse_data.ground_truth for every pair of a load() result, plus its layout metadata."""
    gt = red.ground_truth(S["pairs"][["exp", "a", "b"]], S["pos"], S["walls"], S["tag_height"], S["ceiling"])
    return pd.concat([gt, S["pairs"].drop(columns=["exp", "a", "b"])], axis=1)


def fit_cache_path(band, freq_power, constrained, model, sim_dir=SIM_DIR, tag=""):
    return red.CACHE_DIR / f"simfit_{Path(sim_dir).name}{tag}_{band[0]}-{band[1]}_p{freq_power}_{model}_{int(constrained)}.pkl"


def solve_cached(G_all, rows, freqs, band, freq_power, constrained, model, sim_dir=SIM_DIR, tag=""):
    """red.solve for the links rows (indices into G_all = load()["G"]), cached per link in .cache/: links fitted
    before are read back, only the missing ones are fitted (each link's fit is independent of the others).
    tag: names a different G_all (e.g. its noise settings), so its fits are cached apart. Returns a DataFrame indexed
    by rows."""
    rows = np.asarray(rows)
    cache = fit_cache_path(band, freq_power, constrained, model, sim_dir, tag)
    done = pd.read_pickle(cache) if cache.exists() else None
    missing = rows if done is None else rows[~np.isin(rows, done.index)]
    if len(missing):
        new = red.solve(G_all[missing], freqs, band, freq_power, constrained, model=model).set_axis(missing)
        done = new if done is None else pd.concat([done, new])
        red.CACHE_DIR.mkdir(exist_ok=True)
        done.to_pickle(cache)
    return done.loc[rows]


def packet_levels(exp, a, b, exciter=0, freq_mhz=875, sim_dir=SIM_DIR):
    """The six envelope-detector levels of one link in both directions, as the simulator computes them (noise-free:
    one value per Tx state, no ADC samples). Returns {(rx, tx): dict(y = |A h_rx + γ_m A h_tx h12| (√W, 6),
    dbm = detector input power (6), gamma = Tx states Γ_m (6, complex), theta_deg = the simulator's unidirectional
    phase)} for (a, b) and (b, a), states in CHANNELS order (1, 3, 4, 6, 7, 8)."""
    cfg = pickle.load(open(Path(sim_dir) / "run_config.pkl", "rb"))
    s = pickle.load(open(Path(sim_dir) / f"sim_{int(exp):05d}.pkl", "rb"))
    assert str(s["exp"]) == str(exp)
    tags = list(s["tag_numbers"].astype(int))
    fi = list(np.round(np.asarray(s["freqs_hz"]) / 1e6).astype(int)).index(int(freq_mhz))
    ia, ib = tags.index(a), tags.index(b)
    k = next(k for k, (i, j) in enumerate(s["pairs"]) if {i, j} == {ia, ib})
    A = tes.exciter_amplitude(cfg["EXCITER_POWER_DBM"])
    h12 = s["h_link"][k, 0, fi]
    out = {}
    for rx, tx in ((ia, ib), (ib, ia)):
        Gam = 10 ** (cfg["CAL_AMP_DB"][s["tag_cal"][tx]][:, fi] / 20) * np.exp(1j * cfg["CAL_PHASE_RAD"][s["tag_cal"][tx]][:, fi])
        y = np.abs(A * s["h_exc"][exciter, rx, fi] + (1 - Gam) * A * s["h_exc"][exciter, tx, fi] * h12)
        d = 0 if (rx, tx) == tuple(s["pairs"][k]) else 1        # theta_deg direction 0: Rx = pairs[:, 0]
        out[(tags[rx], tags[tx])] = {"y": y, "dbm": 10 * np.log10(y ** 2 / 1e-3), "gamma": Gam,
                                     "theta_deg": float(s["theta_deg"][exciter, k, d, fi])}
    return out


# ---------------------------------------------------------------- detector voltage and mV noise

def G_from_levels(Y, gamma):
    """G (pairs, F) from envelope levels Y (pairs, 2, exciters, 6, F) and Tx states gamma (pairs, 2, 6, F): six-state
    LS → ẑ per direction and exciter, G = ẑ_a ẑ_b, mean over the exciters (as tag_ellipse_solver.G_from_signals)."""
    z = [tes.solve_six_states(Y[:, d], gamma[:, d][:, None]) for d in (0, 1)]
    return (z[0] * z[1]).mean(axis=1)


def pv_table(S, cfg_hw):
    """PV polynomials (dBm = p0 ln(mV)² + p1 ln(mV) + p2) per calibration tag and tone: (n_cal, F, 3), in the order of
    S["cfg"]["CAL_MACS"] (the sim's MACs, written with _ instead of :)."""
    macs = [m.replace("_", ":") for m in S["cfg"]["CAL_MACS"]]
    out = np.array([[cfg_hw["pv"][m][float(round(f / 1e6) * 1e6)]["polynomial"] for f in S["freqs"]] for m in macs])
    assert out.shape[-1] == 3, "PV polynomials of degree 2 expected"
    return out


def level_dbm(Y):
    """Detector input power [dBm] of envelope levels in √W."""
    return 20 * np.log10(Y) + 30


def dbm_to_mv(dbm, pv):
    """Invert dBm = p0 u² + p1 u + p2, u = ln(mV), on the increasing branch. A power below the polynomial's minimum
    (the detector cannot read lower) gives the voltage at that minimum."""
    p0, p1, p2 = pv[..., 0], pv[..., 1], pv[..., 2]
    disc = np.maximum(p1 ** 2 - 4 * p0 * (p2 - dbm), 0.0)
    return np.exp((-p1 + np.sqrt(disc)) / (2 * p0))


def below_pv(dbm, pv):
    """True where a power is below the PV polynomial's minimum (dbm_to_mv clips it there)."""
    return pv[..., 1] ** 2 - 4 * pv[..., 0] * (pv[..., 2] - dbm) < 0


def mv_to_dbm(mv, pv):
    u = np.log(mv)
    return pv[..., 0] * u ** 2 + pv[..., 1] * u + pv[..., 2]


def level_mv(S, pv_tab, offset_db=0.0):
    """Detector voltage [mV] of every envelope level (pairs, 2, exciters, 6, F) after shifting the power by offset_db,
    through the Rx tag's PV polynomial at each tone."""
    pv = pv_tab[S["rx_cal"]][:, :, None, None]                     # (pairs, 2, 1, 1, F, 3)
    return dbm_to_mv(level_dbm(S["Y"].astype(float)) + offset_db, pv)


def noisy_G(S, pv_tab, noise_mv, offset_db, seed=0, floor_mv=0.01):
    """G with Gaussian detector noise: every level (each of the 6 states, each exciter, direction and tone) → power
    + offset_db → mV (Rx PV polynomial) → + N(0, noise_mv²) → back to dBm and √W (− offset_db) → G_from_levels.
    The noise is drawn for every link at once from `seed`, so a link's noise does not depend on which links are used.
    Levels below the PV polynomial's range start at its lowest voltage; voltages pushed below floor_mv by the noise
    are set to floor_mv. Returns (G (pairs, F), fraction of levels floored, noisy voltages [mV] (pairs, 2, exciters,
    6, F))."""
    pv = pv_tab[S["rx_cal"]][:, :, None, None]
    mv = level_mv(S, pv_tab, offset_db)
    mv_n = mv + np.random.default_rng(seed).normal(0.0, noise_mv, mv.shape)
    floored = np.mean(mv_n < floor_mv)
    Y_n = 10 ** ((mv_to_dbm(np.maximum(mv_n, floor_mv), pv) - 30 - offset_db) / 20)
    return G_from_levels(Y_n, S["gamma"]), float(floored), mv_n
