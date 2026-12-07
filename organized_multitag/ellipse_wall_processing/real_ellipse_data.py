"""Real room-sweep data (organized_multitag/roomsweeps_data) in the form tag_ellipse_solver.py needs: G = ẑ_a ẑ_b per
tag pair from the envelope detectors, plus a geometric ground truth for the reflection ellipses.

Signals. Every row of an experiment CSV is one (Rx, Tx, frequency, run): the Rx tag's envelope detector while the Tx
tag cycles its six states (channels 1, 3, 4, 6, 7, 8). The per-channel voltages (Channel_<k>_p70 of the improvedv2
CSV, the 70th-percentile aggregate the pipeline uses) go through the Rx tag's PV polynomial to an amplitude
(phase_calc_improved.mv_to_amplitude), the Tx tag's VNA S11 (linear, v2) gives its states Γ_m and γ_m = 1 − Γ_m as in
the simulator, and tag_ellipse_solver.solve_six_states returns ẑ per direction. G = ẑ_a ẑ_b (a sign or constant
offset in γ cancels or is absorbed by the LS constant). The real hardware has an extra ≈2.65 ns delay per direction
(sim2real study, reprocess_improvedv3.py), i.e. G carries e^{-j2πf·2τ}: remove it with delay_ns, or the fitted L12 and
L'12 are each ≈ cτ = 0.79 m too long. G is averaged over the three runs.

Ground truth. Tags sit on floor labels (positions.txt / the leapfrog pattern), at the label markers of the room scan
(roomscans/merged_markers.csv), TAG_HEIGHT_M above the floor. Walls are the planes found in the scan by
roomsweeps_wall_distance.find_walls() (point, unit normal into the room); floor z = 0, ceiling CEILING_M. For a plane
at distances s_a, s_b from the two tags, the specular bounce (= the major axis 2a of the ellipse with foci a, b that is
tangent to the plane) has length √(d_par² + (s_a + s_b)²), d_par the tag separation parallel to the plane.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "phase_calc_improvements"), str(ROOT / "roomsweeps_processing")]

import tag_ellipse_solver as tes                                                   # noqa: E402

DATA_DIR = ROOT / "roomsweeps_data"
CACHE_DIR = ROOT / ".cache"
CHANNELS = (1, 3, 4, 6, 7, 8)
AGG = "p70"                 # per-channel aggregate used by the pipeline (v1+); "median" also stored
TAG_HEIGHT_M = 1.0          # tags 1 m above the floor (user, 2026-11-03)
CEILING_M = 3.51            # 99.5th percentile of the scan's z
DELAY_NS = 2.65             # real-hardware delay per direction (reprocess_improvedv3.py)


# ---------------------------------------------------------------- experiments and raw channel voltages

def experiments():
    return sorted((d.name for d in DATA_DIR.iterdir() if d.is_dir()), key=int)


def experiment_csv(exp, version="_improvedv2"):
    (f,) = [p for p in (DATA_DIR / exp).glob(f"*{version}.csv")]
    return f


def _extract(exp):
    f = experiment_csv(exp)
    cache = CACHE_DIR / f"envelopes_{exp}_{f.stem}.pkl"
    if cache.exists():
        return cache
    cols = {"Rx": "rx", "Tx": "tx", "Frequency (MHz)": "freq_mhz", "Run Exp Num": "run"}
    for k in CHANNELS:
        cols[f"Channel_{k}_p70"] = f"p70_{k}"
        cols[f"Channel_{k}_median"] = f"median_{k}"
    d = pd.read_csv(f, usecols=list(cols)).rename(columns=cols)
    d["rx"], d["tx"] = d.rx.str.replace("Tag", "").astype(int), d.tx.str.replace("Tag", "").astype(int)
    CACHE_DIR.mkdir(exist_ok=True)
    d.to_pickle(cache)
    return cache


def load_envelopes(exps=None, jobs=6):
    """Channel voltages [mV] of every row of the given experiments (cached per experiment in .cache/)."""
    exps = experiments() if exps is None else list(exps)
    with ProcessPoolExecutor(jobs) as ex:
        paths = list(ex.map(_extract, exps))
    return pd.concat([pd.read_pickle(p).assign(exp=e) for e, p in zip(exps, paths)], ignore_index=True)


# ---------------------------------------------------------------- calibration: mV -> amplitude, Tx states

def load_calibration():
    """(cfg with linear S11 and PV polynomials, {tag number: MAC})."""
    import phase_calc_original as pco
    from reprocess_improvedv2 import load_hw_config_v2, MAC_TAG_FILE
    cfg = load_hw_config_v2()
    tag_mac = {int(k.replace("Tag", "")): v for k, v in pco.load_tag_mac_mapping(MAC_TAG_FILE).items()}
    return cfg, tag_mac


def amplitudes(env, cfg, tag_mac, agg=AGG):
    """(rows, 6) envelope amplitudes from the channel voltages via each row's Rx PV polynomial at its frequency."""
    from phase_calc_improved import mv_to_amplitude
    mv = env[[f"{agg}_{k}" for k in CHANNELS]].to_numpy(float)
    out = np.full_like(mv, np.nan)
    for (rx, f), idx in env.groupby(["rx", "freq_mhz"]).indices.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            out[idx] = mv_to_amplitude(mv[idx], tag_mac[rx], cfg, float(f) * 1e6)
    return out


def tag_states(cfg, mac, freqs_hz):
    """γ_m = 1 − Γ_m (6, F) of one tag from its linear VNA S11."""
    g = []
    for ch in CHANNELS:
        s = cfg["s11"][mac][ch]
        amp = np.interp(freqs_hz, s["freq"], s["amp"])
        ph = np.interp(freqs_hz, s["freq"], np.unwrap(s["phase"]))
        g.append(1.0 - amp * np.exp(1j * ph))
    return np.array(g)


# ---------------------------------------------------------------- G per tag pair

def pair_G(env, cfg, tag_mac, delay_ns=DELAY_NS, agg=AGG):
    """G (pairs, F) = mean over runs of ẑ_a ẑ_b · e^{+j2πf·2τ} for every unordered pair a < b of every experiment.
    Returns (pairs DataFrame [exp, a, b], freqs_hz (F,), G)."""
    env = env.assign(_y=list(amplitudes(env, cfg, tag_mac, agg)))
    freqs = np.sort(env.freq_mhz.unique()).astype(float) * 1e6
    F = len(freqs)
    states = {t: tag_states(cfg, tag_mac[t], freqs) for t in tag_mac}
    rows, Gs = [], []
    for exp, e in env.groupby("exp", sort=False):
        runs = np.sort(e.run.unique())
        # y[(rx, tx)] -> (runs, 6, F)
        e = e.sort_values(["rx", "tx", "run", "freq_mhz"])
        Y = {}
        for (rx, tx), g in e.groupby(["rx", "tx"]):
            y = np.stack(g._y.to_numpy()).reshape(len(runs), F, 6)
            Y[(rx, tx)] = np.moveaxis(y, -1, -2)
        tags = sorted({k[0] for k in Y})
        for i, a in enumerate(tags):
            for b in tags[i + 1:]:
                za = tes.solve_six_states(Y[(a, b)], states[b][None])     # a listens while b cycles its states
                zb = tes.solve_six_states(Y[(b, a)], states[a][None])
                G = np.nanmean(za * zb, axis=0) * np.exp(2j * np.pi * freqs * 2 * delay_ns * 1e-9)
                rows.append({"exp": exp, "a": a, "b": b})
                Gs.append(G)
    return pd.DataFrame(rows), freqs, np.array(Gs)


# ---------------------------------------------------------------- geometry and ground truth

def geometry():
    """(positions {exp: DataFrame tag -> label, x, y}, walls {name: (point, normal into the room)})."""
    import roomsweeps_wall_distance as rwd
    pos = {}
    for exp, p in rwd.all_positions().items():
        p = p.copy()
        p[["x", "y"]] = np.array([rwd.markers.loc[int(l), ["x", "y"]].to_numpy(float) for l in p.label])
        pos[exp] = p
    walls = {name.split(" (")[0]: (np.asarray(pt, float), np.asarray(n, float))
             for name, (pt, n, _) in rwd.find_walls().items()}
    return pos, walls


def ground_truth(pairs, pos, walls, tag_height=TAG_HEIGHT_M, ceiling=CEILING_M):
    """pairs + d_m, per-surface reflected path 2a [m] (columns refl_<surface>), the tags' wall distances, and the
    nearest wall / nearest surface (shortest first-order specular path)."""
    out = pairs.copy()
    A = np.array([pos[e].loc[a, ["x", "y"]].to_numpy(float) for e, a in zip(pairs.exp, pairs.a)])
    B = np.array([pos[e].loc[b, ["x", "y"]].to_numpy(float) for e, b in zip(pairs.exp, pairs.b)])
    out["label_a"] = [int(pos[e].loc[a, "label"]) for e, a in zip(pairs.exp, pairs.a)]
    out["label_b"] = [int(pos[e].loc[b, "label"]) for e, b in zip(pairs.exp, pairs.b)]
    out[["ax", "ay"]], out[["bx", "by"]] = A, B
    d = np.linalg.norm(B - A, axis=1)
    out["d_m"] = d
    for name, (pt, n) in walls.items():
        sa, sb = (A - pt) @ n, (B - pt) @ n
        dpar = np.sqrt(np.clip(d ** 2 - (sa - sb) ** 2, 0, None))
        key = name.split()[0].lower().replace("-", "")
        out[f"wall_a_{key}"], out[f"wall_b_{key}"] = sa, sb
        out[f"refl_{key}"] = np.hypot(dpar, sa + sb)
    out["refl_floor"] = np.hypot(d, 2 * tag_height)
    out["refl_ceiling"] = np.hypot(d, 2 * (ceiling - tag_height))
    wall_cols = [c for c in out if c.startswith("refl_") and c not in ("refl_floor", "refl_ceiling")]
    all_cols = wall_cols + ["refl_floor", "refl_ceiling"]
    out["nearest_wall"] = out[wall_cols].idxmin(axis=1).str.replace("refl_", "")
    out["reflected_path_m"] = out[wall_cols].min(axis=1)              # ground truth: nearest wall's ellipse
    out["eccentricity"] = out.d_m / out.reflected_path_m
    out["nearest_surface"] = out[all_cols].idxmin(axis=1).str.replace("refl_", "")
    out["reflected_path_any_m"] = out[all_cols].min(axis=1)
    return out


SIM_DIR = ROOT / "roomsweeps_simulated_data"
SIM_FLOOR_Z, SIM_CEILING_Z = 0.2, 3.5        # ExpRoom: floor slab top, roof underside


def sim_twin(sim_dir=SIM_DIR, exps=None):
    """The simulated twin of the real sweeps (roomsweepTagDatagen, ExpRoom, same 17 layouts, 3 exciters): G from its
    channels through the same envelope → ẑ → G chain (tag_ellipse_solver.G_from_signals, mean over exciters), and its
    geometry in the same form as geometry(). Returns (pairs [exp, a, b], freqs, G, pos, walls, tag_height, ceiling)."""
    import glob
    import pickle
    cfg = pickle.load(open(Path(sim_dir) / "run_config.pkl", "rb"))
    exps = [str(e) for e in (range(1, 18) if exps is None else exps)]
    rows, Gs, pos = [], [], {}
    for f in sorted(glob.glob(str(Path(sim_dir) / "sim_*.pkl"))):
        s = pickle.load(open(f, "rb"))
        if s.get("source") != "real" or str(s["exp"]) not in exps:
            continue
        exp = str(s["exp"])
        t1, t2 = s["pairs"][:, 0], s["pairs"][:, 1]
        cal = lambda t: tes.backscatter_states(cfg["CAL_AMP_DB"][s["tag_cal"][t]], cfg["CAL_PHASE_RAD"][s["tag_cal"][t]])
        sig = {"A": tes.exciter_amplitude(cfg["EXCITER_POWER_DBM"]), "freqs": np.asarray(s["freqs_hz"], float),
               "h1": s["h_exc"][:, t1].transpose(1, 0, 2), "h2": s["h_exc"][:, t2].transpose(1, 0, 2),
               "h12": s["h_link"][:, 0], "gamma1": cal(t1), "gamma2": cal(t2)}
        Gs.append(tes.G_from_signals(sig))
        tags = s["tag_numbers"]
        rows += [{"exp": exp, "a": int(tags[i]), "b": int(tags[j])} for i, j in zip(t1, t2)]
        pos[exp] = pd.DataFrame({"label": s["labels"], "x": s["positions"][:, 0], "y": s["positions"][:, 1]},
                                index=pd.Index(tags.astype(int), name="tag"))
        freqs = sig["freqs"]
    W = cfg["WALLS"]
    walls = {"Row-1 wall": (np.array([0.0, W["y_min"]]), np.array([0.0, 1.0])),
             "Row-8 wall": (np.array([0.0, W["y_max"]]), np.array([0.0, -1.0])),
             "Edge01 wall": (np.array([W["x_min"], 0.0]), np.array([1.0, 0.0])),     # beyond column 16 (−x)
             "Edge02 wall": (np.array([W["x_max"], 0.0]), np.array([-1.0, 0.0]))}    # beyond column 0 (+x)
    return (pd.DataFrame(rows), freqs, np.array(Gs).reshape(-1, len(freqs)), pos, walls,
            cfg["Z_HEIGHT"] - SIM_FLOOR_Z, SIM_CEILING_Z - SIM_FLOOR_Z)


def solve(G, freqs, freq_range_mhz=(850, 950), freq_power=2, constrained=True, min_gap=None, model="clutter",
          n_starts=3):
    """tag_ellipse_solver on real (or twin) G: band selection, (f/f̄)^power compensation, then the fit.
    model="clutter" (default): direct + main reflector + lumped clutter (tag_ellipse.pdf §13), L'12 = stronger
    non-direct path; model="single": direct + one reflector (§10, constrained = c1² = 4c0c2 refinement)."""
    keep = (freqs >= freq_range_mhz[0] * 1e6) & (freqs <= freq_range_mhz[1] * 1e6)
    f = freqs[keep]
    Gb = tes.compensate_amplitude(G[:, keep], f, freq_power)
    return tes.fit_ellipses(Gb, f, model=model, constrained=constrained, min_gap=min_gap, n_starts=n_starts)
