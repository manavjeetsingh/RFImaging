"""Train on the real room sweeps, test on other real datasets: L12 (distance SVR) and eccentricity (ecc_svr features).

Datasets (improvedv4 CSVs, mpp_testing_multifeq_775-995*_improvedv4.csv, one folder per experiment; written by
phase_calc_improvements/reprocess_improvedv4.py from the collection CSVs):
  roomsweeps  organized_multitag/roomsweeps_data             training set (all 17 experiments, every pair)
  multitag    RFImaging/multitag                             16 experiments; tag xyz from points.csv (own scan per
                                                             experiment), put into the shared room frame with
                                                             multitag_ml_training/room_alignment.py; walls = the four
                                                             walls of that frame (from its aligned wall points)
  rfgen       organized_multitag/multitag_organized_rf_gen_data   12 experiments, same room, floor labels and scan as the
                                                             room sweeps (positions.txt -> label markers, find_walls())

All three go through one chain, so train and test features match: v4's robust MPP extraction and percentile channel
values (Channel_<k>_p70; rfgen: Channel_<k>_p30, the RF generator's aggregate, from its own
<stem>_improvedv4_p30.csv so the p70 _improvedv4.csv stays for the rfgen_processing scripts) -> Rx PV polynomial -> six-state LS with the Tx linear S11 -> G = ẑaẑb (mean of the
runs, red.DELAY_NS per direction removed); v4's PV Out Of Range flag. The distance SVR uses the bidirectional phase
θ_ab = ((Θ_a + Θ_b)/2) mod π of v4's unidirectional phases (linear S11, p70, 2.5 ns removed), paired as
multitag/linkFeatures_linPhaseCalc.py does (the features of ML_ranging_multitag_SVR).

Ground truth per pair: d = 3-D tag distance; e = d / 2a for the nearest wall (2a = √(d² − (s_a − s_b)² + (s_a + s_b)²)).
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import real_ellipse_data as red

RF_ROOT = red.ROOT.parent
DATASETS = {"roomsweeps": red.DATA_DIR, "multitag": RF_ROOT / "multitag",
            "rfgen": red.ROOT / "multitag_organized_rf_gen_data"}
AGG = red.AGG      # p70: the channel aggregate of every dataset but those in PERCENTILE
PERCENTILE = {"rfgen": 30}          # dataset -> channel-aggregate percentile, read from <stem>_improvedv4_p<q>.csv


def version(name):
    """Processed-CSV suffix of a dataset: _improvedv4, or _improvedv4_p<q> for those in PERCENTILE."""
    return red.DATA_VERSION + (f"_p{PERCENTILE[name]}" if name in PERCENTILE else "")


def agg(name):
    return f"p{PERCENTILE[name]}" if name in PERCENTILE else AGG
MULTITAG_ALIAS = {**{i: i for i in range(1, 11)}, 15: 11, 16: 12, 17: 13, 18: 14, 19: 15}   # tag -> points.csv row + 1
MULTITAG_ALIGN_CSV = RF_ROOT / "multitag" / "cluster_features_K10_P1_aligned.csv"
FREQS_MHZ = (775, 785, 795, 805, 825, 835, 845, 855, 865, 875, 885, 895, 905, 915, 925, 935, 945, 955, 965, 975,
             985, 995)                    # the room sweeps' tones
RUNS = (0, 1, 2)


def processed_csv(name, exp):
    return red.experiment_csv(exp, version(name), data_dir=DATASETS[name])


def _process_p(src, q, suffix):
    """reprocess_improvedv4 at percentile q into <stem><suffix>.csv; malformed lines (rfgen exp 5) are dropped
    through a scratch copy."""
    import tempfile
    import reprocess_improvedv4 as v4
    try:
        return v4.process_csv(src, percentile=q, suffix=suffix)
    except pd.errors.ParserError:
        df = pd.read_csv(src, dtype=str, keep_default_na=False, on_bad_lines="skip")
        with tempfile.TemporaryDirectory() as tmp:
            c = Path(tmp) / src.name
            df.to_csv(c, index=False)
            msg = v4.process_csv(c, percentile=q, suffix=suffix)
            (Path(tmp) / f"{src.stem}{suffix}.csv").replace(src.with_name(f"{src.stem}{suffix}.csv"))
        return f"{src.parent.name}: (malformed lines dropped) " + msg


def ensure_processed(name, jobs=12):
    """Write the <stem>_improvedv4_p<q>.csv of every experiment of a PERCENTILE dataset that lacks one (from the
    collection CSV, at that percentile), in parallel."""
    if name not in PERCENTILE:
        return
    import re
    todo = []
    for d in sorted((d for d in DATASETS[name].iterdir() if d.is_dir() and d.name.isdigit()), key=lambda d: int(d.name)):
        (src,) = [c for c in d.glob("mpp_testing_multifeq_775-995*.csv") if not re.search(r"_improvedv\d+(_p\d+)?$", c.stem)]
        if not (d / f"{src.stem}{version(name)}.csv").exists():
            todo.append(src)
    if todo:
        print(f"{name}: processing {len(todo)} experiments at p{PERCENTILE[name]} -> *{version(name)}.csv")
        with ProcessPoolExecutor(min(jobs, len(todo))) as ex:
            for msg in ex.map(_process_p, todo, [PERCENTILE[name]] * len(todo), [version(name)] * len(todo)):
                print("  " + msg, flush=True)


def experiments(name):
    ensure_processed(name)
    out = [d.name for d in DATASETS[name].iterdir()
           if d.is_dir() and d.name.isdigit() and any(d.glob(f"mpp_testing_multifeq_775-995*{version(name)}.csv"))]
    return sorted(out, key=int)


# ---------------------------------------------------------------- per-experiment extraction (cached)

def _extract(args):
    name, exp = args
    f = processed_csv(name, exp)
    cache = red.CACHE_DIR / f"xd_{name}_{exp}_{f.stem}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    df = red.read_processed_csv(f, agg(name))
    # the 22 tones of the room sweeps (rfgen adds 815 MHz) and runs 0-2; malformed rows (rfgen exp 5) are dropped and
    # their slots left NaN, so every (Rx, Tx) keeps the full run x frequency grid that pair_G needs
    keys = ["rx", "tx", "freq_mhz", "run"]
    df = df[df.freq_mhz.isin(FREQS_MHZ) & df.run.isin(RUNS)]
    if df.duplicated(keys).any():                                   # repetitions: mean voltages, circular-mean phase
        df = df.assign(_c=np.exp(1j * df.theta_dir))
        g = df.groupby(keys)
        df = g.mean(numeric_only=True).drop(columns=["theta_dir"]).assign(
            theta_dir=np.angle(g._c.mean()), pv_out=g.pv_out.max()).reset_index().drop(columns=["_c"], errors="ignore")
    df = df.set_index(keys)
    tags = sorted(set(df.index.get_level_values("rx")))
    full = pd.MultiIndex.from_tuples([(r, t, f_, u) for r in tags for t in tags if r != t for f_ in FREQS_MHZ
                                      for u in RUNS], names=keys)
    n_missing = len(full.difference(df.index))
    out = df.reindex(full).reset_index()
    out["freq_mhz"] = out.freq_mhz.astype(int)
    if n_missing:
        print(f"{name} exp {exp}: {n_missing} of {len(full)} rows missing or malformed (NaN)")
    out = out.assign(exp=exp)
    red.CACHE_DIR.mkdir(exist_ok=True)
    out.to_pickle(cache)
    return out


def load_env(name, jobs=6):
    exps = experiments(name)
    with ProcessPoolExecutor(jobs) as ex:
        return pd.concat(list(ex.map(_extract, [(name, e) for e in exps])), ignore_index=True)


link_theta = red.link_theta


# ---------------------------------------------------------------- geometry and ground truth

def _axis_walls(points, lo=(-0.5, -0.5), hi=(9.5, 9.5), step=0.02):
    """Four axis-aligned walls of the multitag room frame: the densest x / y layers near each end of the scan."""
    walls = {}
    for ax, (n_lo, n_hi) in enumerate((("x_min", "x_max"), ("y_min", "y_max"))):
        v = points[:, ax]
        h, e = np.histogram(v, np.arange(lo[ax], hi[ax], step))
        c = (e[:-1] + e[1:]) / 2
        mid = np.median(v)
        lo_pk, hi_pk = c[c < mid][np.argmax(h[c < mid])], c[c > mid][np.argmax(h[c > mid])]
        nvec = np.eye(3)[ax][:2]
        walls[n_lo] = (np.where(np.arange(2) == ax, lo_pk, 0.0), nvec)
        walls[n_hi] = (np.where(np.arange(2) == ax, hi_pk, 0.0), -nvec)
    return walls


def geometry(name):
    """(positions {exp: DataFrame index tag -> x, y, z}, walls {name: (point xy, unit normal into the room)})."""
    if name == "roomsweeps":
        pos, walls = red.geometry()
        return {e: p.assign(z=red.TAG_HEIGHT_M) for e, p in pos.items()}, walls
    if name == "rfgen":
        import roomsweeps_wall_distance as rwd
        _, walls = red.geometry()
        pos = {}
        for e in experiments(name):
            p = pd.read_csv(DATASETS[name] / e / "positions.txt", skipinitialspace=True)
            p.columns = ["tag", "label"]
            p = p.set_index("tag")
            xy = np.array([rwd.markers.loc[int(l), ["x", "y"]].to_numpy(float) for l in p.label])
            pos[e] = p.assign(x=xy[:, 0], y=xy[:, 1], z=red.TAG_HEIGHT_M)
        return pos, walls
    sys.path.insert(0, str(RF_ROOT / "multitag_ml_training"))
    import json
    import room_alignment as ra
    al = ra.load_alignment(str(MULTITAG_ALIGN_CSV), verbose=False)
    d = json.load(open(str(MULTITAG_ALIGN_CSV).replace(".csv", ".room_alignment.json")))
    LR = {int(k): np.asarray(v) for k, v in d["level_rot"].items()}
    z = np.load(str(MULTITAG_ALIGN_CSV).replace(".csv", ".room_alignment_walls.npz"))
    walls = _axis_walls(np.concatenate([z[k] for k in z.files]))
    pos = {}
    for e in experiments(name):
        P = pd.read_csv(DATASETS[name] / e / "points.csv")[["x", "y", "z"]].to_numpy(float)
        Q = al.to_room(int(e), P @ LR[int(e)].T)
        tags = [t for t, i in MULTITAG_ALIAS.items() if i <= len(Q)]
        pos[e] = pd.DataFrame(Q[[MULTITAG_ALIAS[t] - 1 for t in tags]], columns=["x", "y", "z"],
                              index=pd.Index(tags, name="tag"))
    return pos, walls


def ground_truth(pairs, pos, walls):
    A = np.array([pos[e].loc[a, ["x", "y", "z"]].to_numpy(float) for e, a in zip(pairs.exp, pairs.a)])
    B = np.array([pos[e].loc[b, ["x", "y", "z"]].to_numpy(float) for e, b in zip(pairs.exp, pairs.b)])
    out = pairs.copy()
    d = np.linalg.norm(B - A, axis=1)
    refl, dist = {}, []
    for wn, (pt, n) in walls.items():
        sa, sb = (A[:, :2] - pt) @ n, (B[:, :2] - pt) @ n
        refl[wn] = np.hypot(np.sqrt(np.clip(d ** 2 - (sa - sb) ** 2, 0, None)), sa + sb)
        dist.append(np.maximum(sa, sb))
    R = pd.DataFrame(refl)
    k = R.to_numpy().argmin(axis=1)
    out["d_m"] = d
    out["nearest_wall"] = R.idxmin(axis=1).to_numpy()
    out["reflected_path_m"] = R.min(axis=1).to_numpy()
    out["eccentricity"] = d / out.reflected_path_m
    out["nearest_wall_dist_m"] = np.column_stack(dist)[np.arange(len(out)), k]   # farther tag from the nearest wall
    return out


# ---------------------------------------------------------------- one dataset -> per-pair table + G

def prepare(name, solve_band=(775, 995)):
    """Per-pair DataFrame (ground truth, envelope fit, quality, per-run θ) and G for one dataset (cached)."""
    import pickle
    import ecc_svr as es
    cache = red.CACHE_DIR / f"xd_prepared_{name}{version(name)}_s11delay{red.DELAY_NS:g}ns.pkl"   # delay in the Tx S11 (older caches: on G)
    if cache.exists():
        out = pickle.load(open(cache, "rb"))
        if "nearest_wall_dist_m" not in out["df"]:          # caches written before that column existed
            g = ground_truth(out["df"][["exp", "a", "b"]], *geometry(name))
            assert np.allclose(g.d_m, out["df"].d_m)
            out["df"]["nearest_wall_dist_m"] = g.nearest_wall_dist_m.to_numpy()
            pickle.dump(out, open(cache, "wb"))
        return out
    env = load_env(name)
    cfg, tag_mac = red.load_calibration()
    pairs, freqs, G = red.pair_G(env, cfg, tag_mac, agg=agg(name))
    pos, walls = geometry(name)
    gt = ground_truth(pairs, pos, walls)
    fit = red.solve(G, freqs, solve_band, 2, True, model="clutter")
    q = es.pair_quality(env, cfg, tag_mac, agg=agg(name))
    df = pd.concat([gt, fit], axis=1).merge(q, on=["exp", "a", "b"], how="left")
    out = {"df": df, "G": G, "freqs": freqs, "theta": link_theta(env), "walls": walls}
    pickle.dump(out, open(cache, "wb"))
    return out


# ---------------------------------------------------------------- distance SVR (features of ML_ranging_multitag_SVR)

def theta_wide(theta, freqs_mhz):
    w = theta.pivot_table(index=["exp", "a", "b", "run"], columns="freq_mhz", values="theta")[list(freqs_mhz)]
    return w.dropna()


def distance_svr_fit(theta, df, freqs_mhz):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    w = theta_wide(theta, freqs_mhz)
    y = df.set_index(["exp", "a", "b"]).d_m.reindex(w.index.droplevel("run")).to_numpy()
    X = red.svr_features(w.to_numpy(), np.asarray(freqs_mhz, float))
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", epsilon=0.01)).fit(X, y)


def distance_svr_predict(model, theta, freqs_mhz, min_dist=0.1):
    """Per run, then the mean over the runs: Series indexed by (exp, a, b)."""
    w = theta_wide(theta, freqs_mhz)
    p = np.maximum(model.predict(red.svr_features(w.to_numpy(), np.asarray(freqs_mhz, float))), min_dist)
    return pd.Series(p, index=w.index).groupby(level=["exp", "a", "b"]).mean()


def distance_svr_loeo(theta, df, freqs_mhz):
    """Out-of-fold L12 of the training set (each experiment predicted by a model trained on the others)."""
    parts = []
    for e in df.exp.unique():
        m = distance_svr_fit(theta[theta.exp != e], df[df.exp != e], freqs_mhz)
        parts.append(distance_svr_predict(m, theta[theta.exp == e], freqs_mhz))
    return pd.concat(parts)


def attach_L12(df, L12):
    return df.merge(L12.rename("L12_svr").reset_index(), on=["exp", "a", "b"], how="left")
