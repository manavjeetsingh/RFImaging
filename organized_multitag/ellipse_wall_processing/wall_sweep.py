"""Wall-distance sweep: two tags a fixed distance apart, parallel to one wall, moved away from it in 2 cm steps.
G = ẑ_a ẑ_b per position from the envelope detectors, ground truth, and the two L'12 estimates of wall_sweep_real.ipynb.

Data. Two collections of the same sweep (DATA_SOURCES): "bladerf" (organized_multitag/wall_dist_bladerf_data, bladeRF
transmitter, 70th-percentile channel aggregate) and "rfgen" (wall_dist_rfgen_data, RF generator, 30th percentile, which
the collection CSV records in its 'Aggregation Percentile' column). One collection CSV per position, named
<s>cm_775-995MHz_3runs_<stamp>.csv with s the tags' distance from the wall (cm); t2tdist.txt holds the tag-to-tag
distance ("120cm"). Every file is read through its improvedv4 CSV (phase_calc_improvements/reprocess_improvedv4.py:
robust MPP extraction, Channel_<k>_p70 or _p30, linear S11, PV flag), never through the collection CSV's
Channel_<k>_median; a missing or older-than-its-collection improvedv4 CSV is (re)processed on load. Several CSVs at the
same wall distance (a repeated position): load_sweep(repeats="separate") keeps each as its own reading (one row of G
per file, same s), repeats="pool" merges them into one position (runs renumbered one after the other, G the mean over
all of them). A run missing any (direction, frequency) row is dropped with a warning. G per position comes from real_ellipse_data.pair_G (PV polynomial ->
six-state LS with the Tx S11 moved to the antenna by red.DELAY_NS -> G = ẑ_a ẑ_b, mean of the 3 runs).

Ground truth. Both tags at distance s from the wall, d apart and parallel to it: the direct path L12 = d, the wall bounce
(= the major axis of the ellipse with foci at the tags that touches the wall) L'12 = √(d² + (2s)²), e = d / L'12.
"""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import real_ellipse_data as red

DATA_SOURCES = {"bladerf": red.ROOT / "wall_dist_bladerf_data",     # bladeRF Tx, p70
                "rfgen": red.ROOT / "wall_dist_rfgen_data"}         # RF generator, p30
SOURCE_PERCENTILE = {"bladerf": 70, "rfgen": 30}                   # channel aggregate of each source
DATA_DIR = DATA_SOURCES["bladerf"]
C = 299792458.0


def source_dir(source):
    """A DATA_SOURCES key ("bladerf", "rfgen") or a folder."""
    return DATA_SOURCES[source] if source in DATA_SOURCES else Path(source)


def tag_distance_m(data_dir=DATA_DIR):
    """Tag-to-tag distance from t2tdist.txt (e.g. "120cm"). A folder without one falls back to the bladeRF sweep's
    (same setup), with a warning."""
    f = Path(data_dir) / "t2tdist.txt"
    if not f.exists():
        warnings.warn(f"{f} missing: using {DATA_SOURCES['bladerf'].name}/t2tdist.txt")
        f = DATA_SOURCES["bladerf"] / "t2tdist.txt"
    txt = f.read_text().strip()
    m = re.fullmatch(r"([\d.]+)\s*(cm|m)", txt)
    if not m:
        raise ValueError(f"t2tdist.txt: cannot read {txt!r}")
    return float(m.group(1)) / (100 if m.group(2) == "cm" else 1)


def position_csvs(data_dir=DATA_DIR, version=red.DATA_VERSION, process=True, percentile=None):
    """{wall distance in cm: [processed CSVs at that distance, oldest first]}. A collection CSV whose processed version is missing, older than it (the
    collection was still being written) or holds another aggregate than p<percentile> is (re)processed first with
    reprocess_improvedv4 at that percentile (None: the CSV's 'Aggregation Percentile', else 70, and no aggregate
    check); with process=False that raises instead."""
    out = {}
    for f in Path(data_dir).glob("*cm_775-995MHz_3runs_*.csv"):
        if re.search(r"_improvedv\d+(_p\d+)?$", f.stem):
            continue
        p = f.with_name(f"{f.stem}{version}.csv")
        if (not p.exists() or p.stat().st_mtime < f.stat().st_mtime
                or (percentile is not None and red.processed_agg(p) != f"p{percentile:g}")):
            if not process or version != "_improvedv4":
                raise FileNotFoundError(f"{p.name} missing, stale or not p{percentile}: run "
                                        f"reprocess_improvedv4.process_csv on {f.name}")
            import reprocess_improvedv4 as v4
            print("  " + v4.process_csv(f, overwrite=True, percentile=percentile))
        out.setdefault(int(re.match(r"(\d+)cm_", f.name).group(1)), []).append(p)
    return {s: sorted(ps, key=lambda p: p.name) for s, ps in sorted(out.items())}     # name ends in the time stamp


def _complete_runs(d, name):
    """d without the runs that miss a (rx, tx, frequency) row, so every run has the full (directions, F) grid."""
    full = d.groupby(["rx", "tx"]).ngroups * d.freq_mhz.nunique()
    n = d.groupby("run").apply(lambda g: len(g.drop_duplicates(["rx", "tx", "freq_mhz"])), include_groups=False)
    bad = n.index[n < full]
    if len(bad):
        warnings.warn(f"{name}: dropping incomplete run(s) {list(bad)} ({list(n[bad])} of {full} rows)")
    return d[~d.run.isin(bad)]


def load_sweep(data_dir=DATA_DIR, delay_ns=red.DELAY_NS, percentile=None, repeats="separate"):
    """(env rows, readings DataFrame [exp, a, b, s_m, rep, n_reps, n_files, n_runs], freqs_hz, G (readings, F)) sorted
    by wall distance, then collection time.
    data_dir: a folder or a DATA_SOURCES key. percentile: channel aggregate p<percentile> to use (positions processed
    with another one are reprocessed); None = SOURCE_PERCENTILE of a DATA_SOURCES key, else whatever the files hold.
    repeats: "separate" = one reading per CSV (exp "<s>_<rep>", rep = 0, 1, ... in collection order at that distance);
    "pool" = one reading per distance (exp "<s>", rep 0), the runs of all its CSVs together. n_reps = CSVs at that
    distance. env.attrs["agg"] is the aggregate used ("p70" or "p30")."""
    if repeats not in ("separate", "pool"):
        raise ValueError(f"repeats={repeats!r}: 'separate' or 'pool'")
    if percentile is None and isinstance(data_dir, str) and data_dir in SOURCE_PERCENTILE:
        percentile = SOURCE_PERCENTILE[data_dir]
    csvs = position_csvs(source_dir(data_dir) if isinstance(data_dir, str) else data_dir, percentile=percentile)
    aggs = {f.name: red.processed_agg(f) for fs in csvs.values() for f in fs}
    if len(set(aggs.values())) != 1:
        raise ValueError(f"positions processed with different aggregates: {aggs}")
    agg = next(iter(aggs.values()))
    parts = []
    for s, fs in csvs.items():
        off = 0
        for k, f in enumerate(fs):
            d = _complete_runs(red.read_processed_csv(f, agg), f.name)
            if d.empty:
                continue
            if repeats == "separate":
                parts.append(d.assign(exp=f"{s}_{k}", file=f.name, file_run=d.run))
            else:                                   # pooled: runs renumbered one after the other
                parts.append(d.assign(exp=str(s), file=f.name, file_run=d.run, run=d.run + off))
                off += int(d.run.max()) + 1
    env = pd.concat(parts, ignore_index=True)
    env.attrs["agg"] = agg
    cfg, tag_mac = red.load_calibration()
    pairs, freqs, G = red.pair_G(env, cfg, tag_mac, delay_ns=delay_ns, agg=agg)
    pairs["s_m"] = pairs.exp.str.split("_").str[0].astype(int) / 100
    pairs["rep"] = pairs.exp.str.split("_").str[1].astype(int) if repeats == "separate" else 0
    pairs["n_reps"] = pairs.s_m.map({s / 100: len(fs) for s, fs in csvs.items()})
    per_pos = env.groupby("exp")
    pairs["n_files"], pairs["n_runs"] = pairs.exp.map(per_pos.file.nunique()), pairs.exp.map(per_pos.run.nunique())
    o = np.lexsort((pairs.rep.to_numpy(), pairs.s_m.to_numpy()))
    return env, pairs.iloc[o].reset_index(drop=True), freqs, G[o]


def ground_truth(pairs, d_m, wall_offset_m=0.0):
    """L12 = d, L'12 = √(d² + (2 (s + offset))²), e = d / L'12. offset: shift between the measured s and the
    effective reflection geometry (antenna centre vs tag edge, wall surface)."""
    s = pairs.s_m + wall_offset_m
    return pairs.assign(d_m=d_m, reflected_path_m=np.hypot(d_m, 2 * s),
                        eccentricity=d_m / np.hypot(d_m, 2 * s), excess_path_m=np.hypot(d_m, 2 * s) - d_m)


# ---------------------------------------------------------------- the sweep as a whole

def _basis(excess, k, d_m, spread=True):
    """[1, g e^{-jkΔ}, g² e^{-2jkΔ}] with g = d / L'12 (1/L spreading of the wall term relative to the direct path):
    G (derotated by the fixed direct path) ∝ (b0 + b1 g e^{-jkΔ})², expanded. A constant factor per frequency (direct path
    phase, delay, gains) is absorbed by the coefficients, so no L12 or delay is needed here."""
    g = d_m / (d_m + excess) if spread else np.ones_like(excess)
    return np.column_stack([np.ones_like(excess, dtype=complex), g * np.exp(-1j * k * excess),
                            g ** 2 * np.exp(-2j * k * excess)])


def sweep_r2(G, freqs, excess, d_m, spread=True):
    """Per frequency: R² of the complex least-squares fit of G over the positions on the two-path wall basis."""
    k = 2 * np.pi * freqs / C
    out = np.empty(len(freqs))
    for j in range(len(freqs)):
        y = G[:, j]
        A = _basis(excess, k[j], d_m, spread)
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        out[j] = 1 - np.sum(abs(y - A @ coef) ** 2) / np.sum(abs(y - y.mean()) ** 2)
    return out


def sweep_fit(G, freqs, excess, d_m, spread=True):
    """Per-frequency coefficients (F, 3) of the two-path wall basis, and the fitted G (positions, F)."""
    k = 2 * np.pi * freqs / C
    coef = np.array([np.linalg.lstsq(_basis(excess, k[j], d_m, spread), G[:, j], rcond=None)[0]
                     for j in range(len(freqs))])
    fitted = np.column_stack([_basis(excess, k[j], d_m, spread) @ coef[j] for j in range(len(freqs))])
    return coef, fitted


def calibrated_Lp12(G, freqs, s_m, excess, d_m, exclude_m=0.04, grid=np.arange(0.0, 2.0001, 0.005), spread=True):
    """Per position: the wall basis' per-frequency coefficients are learned from the *other* positions (those more than
    exclude_m away in s, with their true excess path), then the held-out position's excess path Δ is the grid value whose
    predicted G best matches its measured G over all frequencies (each frequency weighted by 1 / its mean |G|²).
    Returns (L'12 estimate = d + Δ̂, cost curves (positions, grid))."""
    k = 2 * np.pi * freqs / C
    est, costs = np.empty(len(s_m)), np.empty((len(s_m), len(grid)))
    for i in range(len(s_m)):
        tr = np.abs(s_m - s_m[i]) > exclude_m + 1e-9
        cost = np.zeros(len(grid))
        for j in range(len(freqs)):
            coef = np.linalg.lstsq(_basis(excess[tr], k[j], d_m, spread), G[tr, j], rcond=None)[0]
            cost += abs(G[i, j] - _basis(grid, k[j], d_m, spread) @ coef) ** 2 / np.mean(abs(G[tr, j]) ** 2)
        costs[i] = cost
        est[i] = d_m + grid[np.argmin(cost)]
    return est, costs
