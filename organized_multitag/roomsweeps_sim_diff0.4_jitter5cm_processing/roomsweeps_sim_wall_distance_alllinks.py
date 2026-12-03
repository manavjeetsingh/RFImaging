"""Simulated room sweeps: copy of roomsweeps_processing/roomsweeps_wall_distance_alllinks.py that reads
../roomsweeps_simulated_data_diffuse0.4_jitter5cm (T2TSionnaSim/datagen_realistic/roomsweepTagDatagen.py, ExpRoom) instead of the real
roomsweeps_data. The models, features, split and plots are unchanged; only the data layer is replaced:

- experiments: every sim_*.pkl, i.e. the 17 real layouts and the extended sweep over the whole room (--source).
- tag positions: grid (col, row) from the pickles. Real labels 1–136 keep their numbers; extended grid points (col < 0
  beyond column 0, row >= 8 beyond row 8) get ids from 1000 up, so "label pairs" (split, --dedup, --loo-dedup) are
  unique grid-point pairs.
- coordinates: ExpRoom metres (column 0 → 16 along −x, row 1 → 8 along +y), tile 45.72 cm. The nominal length used by
  --length-cm / --min/--max-length-cm stays 46 cm × grid distance as in the real script (e.g. 92 = 2 tiles); the true
  length is scan_length_cm.
- walls: ExpRoom's four wall faces (run_config.pkl), with the real names: Edge02 = x_max (beyond column 0 / the extended
  columns), Edge01 = x_min (beyond column 16), Row-1 = y_min, Row-8 = y_max.
- θ̂, α̂: read from the real-format CSVs the generator writes (<exp>/sim_roomsweep_<exp>_exc<k>.csv) with the real
  script's bidirectional(), so the processing is identical. --exciter k uses exciter k (one "run"); --exciter runs uses
  the three exciters as three runs (median over them, as over the real runs).
- floor parts: the real regions plus Ext0 (columns < 0) and Ext1 (rows 9–14).
- phase noise (--phase-noise JSON, off by default): zero-mean normal noise with a standard deviation in degrees per
  frequency, from a JSON {"<freq MHz>": sd_deg, ..., optional "default": sd_deg} (see phase_noise_example.json).
  By default it is added to every unidirectional phase measurement (each Rx/Tx row of the CSV, independently)
  before θ̂ = ((Θ̂1 + Θ̂2) / 2) mod π, so θ̂ gets ≈ sd/√2 (--phase-noise-level bidirectional: noise on θ̂ itself). The
  training and the test data both get it, each its own independent draw (--phase-noise-on train: training data
  only, the test set stays clean). --phase-noise-copies N trains on N independent noisy draws of every training sample. The split
  is made on the clean dataset and is the same with and without noise. The realised θ̂ noise per frequency is printed.
- attenuation noise (--attn-noise JSON, off by default): the same JSON format, but the standard deviation is relative,
  in percent of the value: each value is multiplied by exp(N(0, sd/100)) (≈ sd % for small sd, never changes sign).
  By default it goes on every unidirectional V and β (each Rx/Tx row, independently) before
  α̂ = ½ (β1/V2 + β2/V1), so α̂ gets ≈ sd % (--attn-noise-level bidirectional: noise on α̂ itself). It can be used
  alone or with --phase-noise; --noise-on / --noise-copies / --noise-seed (alias --phase-noise-on / -copies / -seed)
  apply to both. Phase and attenuation noise come from separate random streams, so adding one doesn't change the
  other's draws. The realised α̂ noise per frequency is printed.
- --data-version original (default) reads the generator's CSVs; improvedv2 reads the _improvedv2 CSVs from
  reestimate_sim_improvedv2.py (S11 magnitude linear in the estimator, matching the real improvedv2 data). Outputs go
  to roomsweeps_sim_wall_distance_alllinks_out/ and carry the source, exciter and data version in their names.

    python roomsweeps_sim_wall_distance_alllinks.py                         # every link, every experiment, exciter 0
    python roomsweeps_sim_wall_distance_alllinks.py --source real           # only the 17 real layouts
    python roomsweeps_sim_wall_distance_alllinks.py --length-cm 92 --no-nets
    python roomsweeps_sim_wall_distance_alllinks.py --exciter runs          # the three exciters as three runs
    python roomsweeps_sim_wall_distance_alllinks.py --data-version improvedv2   # estimator with linear S11
    python roomsweeps_sim_wall_distance_alllinks.py --phase-noise phase_noise_example.json            # noisy train + test data
    python roomsweeps_sim_wall_distance_alllinks.py --phase-noise my_noise.json --noise-copies 5 --noise-on train
    python roomsweeps_sim_wall_distance_alllinks.py --phase-noise my_noise.json --attn-noise attn_noise_example.json

Original description:

Predict a link's distance from the closest wall along its perpendicular, for every link (any direction), from its
bidirectional phase and attenuation.

Like roomsweeps_wall_distance.py (whose functions it uses), but instead of only the links parallel to a pair of walls
it uses every tag pair in every room sweep experiment that has a CSV: grid-aligned, diagonal and knight's-move links
alike. The target is found by casting a ray from the link's midpoint perpendicular to the link, in both directions,
and taking the distance along the ray to the first of the four walls around the grid (find_walls) that it meets:

    M = (A + B) / 2,  d = ± (unit vector of B − A rotated by 90°)
    wall w (point P, unit normal n into the room) is hit at  t = −(M − P)·n / (d·n)   for d·n < 0
    target = 100 · min over walls and both directions of t  (cm)

The walls form a convex region around the grid, so the smallest positive t is where the ray leaves the room. For a
link parallel to a pair of walls this is the same as roomsweeps_wall_distance.py's target (the perpendicular distance
of the midpoint from the closer parallel wall). For a diagonal link the ray meets the wall obliquely, so the target
is longer than the midpoint's perpendicular distance from that wall (kept as `wall_perp_cm` in the output, with the
angle between the link and the hit wall as `angle_deg`, 0 = parallel).

Features, sample construction (median over runs, one sample per link and experiment, --dedup), the 70 / 30 split by
label pair, --loo / --no-loo-dedup and the SVR / MLP / mean-of-train comparison are exactly as in
roomsweeps_wall_distance.py. Next to them (--no-nets: off) two neural networks are trained from scratch on the real
training samples only, with the scratch settings of roomsweeps_wall_distance_posttrain.py:

- Transformer (scratch)   gridsim_wall_distance.TransformerRegressor, one token per frequency [θ̂, α̂], width 64,
                          3 layers, --tf-epochs (100) epochs, batch 32, peak lr --tf-lr (1e-3), weight decay 1e-2
- ResCNN (scratch)        roomsweeps_wall_distance_posttrain.ResCNNRegressor, tokens [θ̂ minus its line fit, centred
                          log α̂] plus the line slope and mean log α̂, width 64, --rescnn-epochs (60) epochs, batch 32,
                          peak lr --rescnn-lr (1e-3), weight decay 1e-2

By default the link direction, length and angle are never features; they are only used to select links
(--min/--max-length-cm, --length-cm, --max-angle-deg) and to break down the errors. With --rel-pos the relative tag
location is added: the link's tag with the lower floor label is put at (0, 0) and the other tag's position relative to
it, (rel_x_cm, rel_y_cm) in the merged room scan's xy, becomes two extra features for every model (SVR / MLP: appended
columns; transformer: per-link features added to the read-out token; ResCNN: appended to its per-link globals).

    python roomsweeps_wall_distance_alllinks.py                          # every link
    python roomsweeps_wall_distance_alllinks.py --length-cm 92           # 92 cm links only (nominal grid length)
    python roomsweeps_wall_distance_alllinks.py --length-cm 46,65,92     # 1-tile, 1-tile diagonal and 2-tile links
    python roomsweeps_wall_distance_alllinks.py --max-length-cm 110      # links up to 110 cm (nominal grid length)
    python roomsweeps_wall_distance_alllinks.py --min-length-cm 90 --max-length-cm 110
    python roomsweeps_wall_distance_alllinks.py --max-angle-deg 5        # only links (nearly) parallel to the hit wall
    python roomsweeps_wall_distance_alllinks.py --max-wall-cm 200        # only links whose ray hits a wall within 200 cm
    python roomsweeps_wall_distance_alllinks.py --no-attn --loo          # phase only, leave one experiment out
    python roomsweeps_wall_distance_alllinks.py --zero-start             # unwrapped phase shifted to 0 at the lowest frequency
    python roomsweeps_wall_distance_alllinks.py --no-unwrap              # raw θ̂ in [0, π)
    python roomsweeps_wall_distance_alllinks.py --dedup                  # each label pair once, from its first experiment
    python roomsweeps_wall_distance_alllinks.py --loo --no-loo-dedup     # … keeping the held-out label pairs' other copies in training
    python roomsweeps_wall_distance_alllinks.py --rel-pos                # + the other tag's location relative to the first
"""
import argparse
import json
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gridsim_processing"))   # gridsim_wall_distance
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "roomsweeps_processing"))  # roomsweeps_wall_distance*
sys.path.insert(0, str(Path(__file__).resolve().parent))                               # roomsweeps_sim_common

from gridsim_wall_distance import TransformerRegressor
from roomsweeps_wall_distance import (FREQ_RANGE, GOAL_CM, BASELINE_COLOR, PART_COLORS, ROOT,
                                      build_dataset, evaluate, fit_predict, wall_distance_cm)
from roomsweeps_wall_distance_posttrain import ResCNN, ResCNNRegressor
import torch
import roomsweeps_sim_common as sim
# the simulated data layer (see roomsweeps_sim_common.py), under the names the real script uses
from roomsweeps_sim_common import (C_MAX, C_MIN, DIR0_REGIONS, DIR1_REGIONS, R_MAX, R_MIN, SIM_DIR, TILE_CM,
                                   all_positions, find_walls, grid_xy, label_grid, link_part)

OUT_DIR = Path(__file__).resolve().parent / "roomsweeps_sim_wall_distance_alllinks_out"
EXCITER = 0                                       # set from --exciter in main()


def has_experiment(exp):
    return sim.has_experiment(exp, EXCITER)


def load_bidir(exp):
    return sim.load_bidir(exp, EXCITER)


# ---------------------------------------------------------------- phase / attenuation noise (--phase-noise, --attn-noise)

PHASE_COL, V_COL, BETA_COL = "Unidirectional Phase (deg)", "Unidirectional V", "Unidirectional beta"


def load_noise_json(path):
    """JSON {"<freq MHz>": sd, ..., optional "default": sd} -> ({freq MHz (float): sd}, default or None)."""
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise SystemExit(f"{path}: expected a JSON object {{\"<freq MHz>\": sd, ...}}")
    default = raw.pop("default", None)
    table = {}
    for k, v in raw.items():
        try:
            table[float(k)] = float(v)
        except ValueError:
            raise SystemExit(f"{path}: key {k!r} is not a frequency in MHz (or \"default\")")
    if any(v < 0 for v in table.values()) or (default is not None and default < 0):
        raise SystemExit(f"{path}: standard deviations must be >= 0")
    return table, (None if default is None else float(default))


def noise_sd_map(freqs, table, default, path):
    """{freq: sd deg} for every frequency in freqs (MHz); frequencies missing from the JSON take "default"."""
    out, missing = {}, []
    for f in sorted(set(np.asarray(freqs, float))):
        if f in table:
            out[f] = table[f]
        elif default is not None:
            out[f] = default
        else:
            missing.append(f)
    if missing:
        raise SystemExit(f"{path}: no standard deviation for {', '.join(f'{f:g}' for f in missing)} MHz "
                         f"(add them or a \"default\")")
    return out


def noisy_bidir(raw, phase=None, attn=None):
    """Bidirectional table of raw (an experiment's real-format rows) with noise; phase / attn: (sd_map, level, rng) or
    None. Phase: zero-mean normal, sd in degrees. Attenuation: multiplicative exp(N(0, sd/100)), sd in percent.
    level "unidirectional": on every Rx/Tx row (phase; V and β independently), then bidirectional() as usual;
    "bidirectional": on θ̂ (mod π) / α̂ after bidirectional()."""
    def sd_of(freqs, spec):
        return freqs.astype(float).map(spec[0]).to_numpy()

    df = raw
    if (phase and phase[1] == "unidirectional") or (attn and attn[1] == "unidirectional"):
        df = raw.copy()
        if phase and phase[1] == "unidirectional":
            sd, rng = sd_of(df["Frequency (MHz)"], phase), phase[2]
            df[PHASE_COL] = (df[PHASE_COL] + rng.normal(0.0, 1.0, len(df)) * sd + 180.0) % 360.0 - 180.0
        if attn and attn[1] == "unidirectional":
            sd, rng = sd_of(df["Frequency (MHz)"], attn) / 100.0, attn[2]
            for col in (V_COL, BETA_COL):
                df[col] = df[col] * np.exp(rng.normal(0.0, 1.0, len(df)) * sd)
    b = sim.bidirectional(df)
    if phase and phase[1] == "bidirectional":
        sd, rng = sd_of(b["freq"], phase), phase[2]
        b["THETA"] = (b["THETA"] + np.deg2rad(rng.normal(0.0, 1.0, len(b)) * sd)) % np.pi
    if attn and attn[1] == "bidirectional":
        sd, rng = sd_of(b["freq"], attn) / 100.0, attn[2]
        b["alpha"] = b["alpha"] * np.exp(rng.normal(0.0, 1.0, len(b)) * sd)
    return b


def with_noisy_training(fit_fn, X_train_copies, X_test):
    """Wrap a fit_fn so the models train on the noisy copies of the training rows (every copy of every row in tr) and
    predict X_test[te] (a separate noisy draw, or clean with --noise-on train). Splits are unaffected: evaluate
    still picks tr / te by the rows of the clean dataset."""
    n = len(X_test)
    X_big = np.vstack([X_test] + list(X_train_copies))

    def fit(X, y, tr, te, seed):
        k = len(X_train_copies)
        tr_big = np.concatenate([tr + (c + 1) * n for c in range(k)])
        # training rows come only from the noisy copies of tr, test rows only from the X_test block
        assert tr_big.min(initial=n) >= n and te.max(initial=-1) < n, "noisy train/test rows overlap"
        assert np.array_equal(np.unique(tr_big % n), np.unique(tr)), "noisy training rows are not the copies of tr"
        return fit_fn(X_big, np.tile(y, k + 1), tr_big, te, seed)
    return fit


def with_leak_guard(fit_fn, meta, loo, loo_dedup):
    """Wrap a fit_fn so every fold is checked before any model sees it (indices are rows of the clean dataset, one
    per link and experiment). Raises AssertionError on a leak. Checked:
      - no row is in both tr and te, and each (experiment, link) is one row (all exciters of an experiment are merged
        into that experiment's rows, so exciter data can't reach another experiment's rows)
      - loo: te is exactly one experiment and tr holds none of its rows, i.e. none of its exciters' data
      - loo with --loo-dedup, and the random split: no label pair (grid-point pair) of te is in tr
    Returns (fit, stats) with stats counting the checked folds."""
    exp_of = meta["exp"].astype(str).to_numpy()
    pair_of = np.array(["-".join(map(str, sorted(p))) for p in zip(meta["label_a"], meta["label_b"])])
    assert not meta.duplicated(["exp", "T1", "T2"]).any(), "a link has more than one row in an experiment"
    stats = {"folds": 0, "train rows of a test pair": 0}

    def fit(X, y, tr, te, seed):
        tr, te = np.asarray(tr), np.asarray(te)
        assert not np.intersect1d(tr, te).size, "a row is in both train and test"
        shared_pairs = np.isin(pair_of[tr], pair_of[te])
        if loo:
            test_exps = np.unique(exp_of[te])
            assert len(test_exps) == 1, f"a leave-one-out fold holds out {len(test_exps)} experiments"
            assert not np.isin(exp_of[tr], test_exps).any(), f"exp {test_exps[0]} (its exciters) is in training"
            if loo_dedup:
                assert not shared_pairs.any(), "a held-out label pair is in training"
        else:
            assert not shared_pairs.any(), "a test label pair is in training"
        stats["folds"] += 1
        stats["train rows of a test pair"] += int(shared_pairs.sum())
        return fit_fn(X, y, tr, te, seed)
    return fit, stats


PARALLEL_DEG = 5.0        # links within this angle of the hit wall count as parallel
ANGLE_CLASSES = [         # (name, upper bound in degrees, scatter marker), angle between the link and the hit wall
    ("parallel (< 5°)", PARALLEL_DEG, "o"),
    ("5–30°", 30.0, "^"),
    ("30–60°", 60.0, "s"),
    ("60–90°", 90.01, "D"),
]


def angle_class(angle_deg):
    return next(name for name, hi, _ in ANGLE_CLASSES if angle_deg < hi)


def short_wall(name):
    return name.split(" (", 1)[0]


# ---------------------------------------------------------------- perpendicular ray -> closest wall

def perpendicular_hit(a, b, walls):
    """Cast a ray from the midpoint of a–b (ExpRoom xy, metres) perpendicular to the link, both ways, and return the first
    wall it meets as {wall, wall_cm (along the ray), wall_perp_cm (midpoint's perpendicular distance from that wall),
    angle_deg (between the link and that wall, 0 = parallel), hit_x, hit_y}."""
    mid = (a + b) / 2
    u = (b - a) / np.linalg.norm(b - a)
    best = None
    for d in (np.array([-u[1], u[0]]), np.array([u[1], -u[0]])):
        for name, (point, normal, _) in walls.items():
            dn = d @ normal
            if dn > -1e-9:            # moving parallel to the wall or away from it (normal points into the room)
                continue
            t = -((mid - point) @ normal) / dn
            if t > 0 and (best is None or t < best[0]):
                best = (t, name, d, normal)
    t, name, d, normal = best
    hit = mid + t * d
    return {"wall": name, "wall_cm": 100 * t, "wall_perp_cm": wall_distance_cm(mid, walls[name]),
            "angle_deg": np.degrees(np.arccos(min(1.0, abs(d @ normal)))), "hit_x": hit[0], "hit_y": hit[1]}


def all_links(positions, exps, walls, min_len_cm=None, max_len_cm=None, max_angle_deg=None, dedup=False,
              max_wall_cm=None, lengths_cm=None):
    """Every tag pair of every experiment with the wall its perpendicular ray hits first (perpendicular_hit). Links are
    filtered on their nominal length (TILE_CM × grid distance: within min/max_len_cm and, if lengths_cm is given, within
    1 cm of one of those lengths), their angle to the hit wall and the distance to it.
    A label pair measured in several experiments gives one row per experiment; with dedup only the first in `exps`."""
    rows, seen = [], set()
    for exp in exps:
        pos = positions[exp]
        tags = sorted(pos.index)
        for i, ta in enumerate(tags):
            for tb in tags[i + 1:]:
                la, lb = pos.loc[ta, "label"], pos.loc[tb, "label"]
                (ca, ra), (cb, rb) = label_grid(la), label_grid(lb)
                length_cm = TILE_CM * np.hypot(ca - cb, ra - rb)
                if (min_len_cm is not None and length_cm < min_len_cm - 0.5) or \
                        (max_len_cm is not None and length_cm > max_len_cm + 0.5):
                    continue
                if lengths_cm is not None and not any(abs(length_cm - l) < 1 for l in lengths_cm):
                    continue
                a, b = grid_xy(ca, ra), grid_xy(cb, rb)
                rel = 100 * (b - a) if la < lb else 100 * (a - b)    # tag with the lower label at (0, 0)
                hit = perpendicular_hit(a, b, walls)
                if max_angle_deg is not None and hit["angle_deg"] > max_angle_deg:
                    continue
                if max_wall_cm is not None and hit["wall_cm"] > max_wall_cm:
                    continue
                key = tuple(sorted((la, lb)))
                if dedup and key in seen:
                    continue
                seen.add(key)
                rows.append({"exp": exp, "T1": ta, "T2": tb, "label_a": la, "label_b": lb,
                             "part": link_part(ca, ra, cb, rb), "d_col": abs(ca - cb), "d_row": abs(ra - rb),
                             "length_cm": length_cm, "scan_length_cm": 100 * np.linalg.norm(a - b),
                             "mid_x": (a[0] + b[0]) / 2, "mid_y": (a[1] + b[1]) / 2,
                             "rel_x_cm": rel[0], "rel_y_cm": rel[1], **hit,
                             "angle_class": angle_class(hit["angle_deg"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- models

REL_POS_COLS = ["rel_x_cm", "rel_y_cm"]


class ResCNNExtraRegressor(ResCNNRegressor):
    """ResCNNRegressor whose per-link globals also include the n_extra columns of X that follow θ̂ (and α̂), e.g. the
    relative tag location. The extra columns ride along appended to the θ̂ tensor so the parent's training loop is
    reused unchanged; _raw splits them off again and appends them to the globals (standardized with them)."""

    def __init__(self, freqs, attn, n_extra, **kw):
        super().__init__(freqs, attn, **kw)
        self.n_extra = n_extra

    def tensors(self, X, y=None):
        th, al, y = super().tensors(X, y)
        start = (2 if self.attn else 1) * len(self.freqs)
        extra = torch.as_tensor(np.asarray(X[:, start:start + self.n_extra]), dtype=torch.float32, device=self.device)
        return torch.cat([th, extra], 1), al, y

    def _raw(self, th, al):
        F = len(self.freqs)
        tok, glob = super()._raw(th[:, :F], al)
        return tok, torch.cat([glob, th[:, F:]], 1)

    def _new_model(self):
        n = 2 if self.attn else 1
        return ResCNN(n, n + self.n_extra, **self.arch).to(self.device)


def make_fit_fn(args, freqs):
    """fit_fn for roomsweeps_wall_distance.evaluate: its SVR / MLP / mean of train plus (if args.nets) a transformer
    and a residual CNN trained from scratch on the training samples. Columns of X after θ̂ (and α̂) (--rel-pos) are
    per-link features: the transformer uses every non-token column that way, the ResCNN gets them as extra globals."""
    F = len(freqs)
    n_extra = len(REL_POS_COLS) if args.rel_pos else 0
    token_cols = np.arange(F)[None] + F * np.arange(2 if args.attn else 1)[:, None]     # (channels, freqs)

    def fit_fn(X, y, tr, te, seed):
        preds, train_mae = fit_predict(X, y, tr, te, seed)
        if not args.nets:
            return preds, train_mae
        nets = {
            "Transformer (scratch)": TransformerRegressor(
                token_cols, epochs=args.tf_epochs, batch_size=args.batch_size, lr=args.tf_lr,
                weight_decay=args.weight_decay, seed=seed, log_every=0, dim=64, layers=3).fit(X[tr], y[tr]),
            "ResCNN (scratch)": (ResCNNExtraRegressor(freqs, args.attn, n_extra) if n_extra
                                 else ResCNNRegressor(freqs, args.attn)).fit(
                X[tr], y[tr], epochs=args.rescnn_epochs, batch_size=args.batch_size, lr=args.rescnn_lr,
                weight_decay=args.weight_decay, seed=seed),
        }
        for name, model in nets.items():
            preds[name] = model.predict(X[te])
            train_mae[name] = mean_absolute_error(y[tr], model.predict(X[tr]))
        return preds, train_mae
    return fit_fn


# ---------------------------------------------------------------- plots

def wall_segments(walls):
    """Each wall line clipped at its intersections with the two walls not parallel to it (the room's corners)."""
    segs = {}
    for name, (p, n, _) in walls.items():
        u = np.array([n[1], -n[0]])
        ts = []
        for other, (q, m, _) in walls.items():
            if other == name or abs(u @ m) < 0.5:
                continue
            ts.append(((q - p) @ m) / (u @ m))      # (p + t u − q)·m = 0
        if len(ts) >= 2:
            segs[name] = (p + min(ts) * u, p + max(ts) * u)
    return segs


def plot_geometry(links, walls, path):
    """The grid, the walls and, for every label pair, its link and the perpendicular ray to the wall it hits."""
    pairs = links.drop_duplicates(["label_a", "label_b"])
    fig, ax = plt.subplots(figsize=(13, 7))
    for name, (s, e) in wall_segments(walls).items():
        ax.plot([s[0], e[0]], [s[1], e[1]], color="#2b2b2b", lw=3, solid_capstyle="round", zorder=1)
        ax.annotate(short_wall(name), (s + e) / 2, fontsize=8, ha="center", va="center", color="#2b2b2b",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"), zorder=5)
    grid = np.array([grid_xy(c, r) for c in range(C_MIN, C_MAX + 1) for r in range(R_MIN, R_MAX + 1)])
    ax.scatter(grid[:, 0], grid[:, 1], s=6, color="#b0b0b0", zorder=2)
    norm = plt.Normalize(pairs.wall_cm.min(), pairs.wall_cm.max())
    cmap = plt.get_cmap("viridis")
    for _, l in pairs.iterrows():
        a, b = grid_xy(*label_grid(l.label_a)), grid_xy(*label_grid(l.label_b))
        c = cmap(norm(l.wall_cm))
        ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=0.6, alpha=0.5, zorder=3)
        ax.plot([l.mid_x, l.hit_x], [l.mid_y, l.hit_y], color=c, lw=0.6, ls=":", alpha=0.7, zorder=3)
    ax.scatter(pairs.hit_x, pairs.hit_y, s=10, c=pairs.wall_cm, cmap=cmap, norm=norm, zorder=4)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="distance along the perpendicular (cm)")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, ExpRoom)")
    ax.set_ylabel("y (m, ExpRoom)")
    ax.set_title(f"{len(pairs)} label pairs: link (solid), perpendicular from its midpoint to the closest wall (dotted)",
                 fontsize=11)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def style(ax):
    ax.grid(color="#e0e0e0", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_predictions(y_test, preds, meta_test, path, title):
    """Predicted vs true, coloured by part of the floor, marker by the link's angle to the hit wall."""
    ncols = len(preds) if len(preds) <= 3 else math.ceil(len(preds) / 2)
    nrows = math.ceil(len(preds) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols + 2.5, 5 * nrows), squeeze=False)
    for ax in axes.flat[len(preds):]:
        ax.set_visible(False)
    def with_boundaries(names):
        out = []
        for i, n in enumerate(names):
            out += [n] + ([f"{n}/{names[i + 1]}"] if i + 1 < len(names) else [])
        return out
    order = [f"{a}, {b}" for a in with_boundaries(list(DIR0_REGIONS)) for b in with_boundaries(list(DIR1_REGIONS))]
    present = set(meta_test["part"])
    part_colors = {part: PART_COLORS[i % len(PART_COLORS)] for i, part in enumerate(p for p in order if p in present)}
    hi = max(y_test.max(), *(p.max() for p in preds.values()))
    pad = 0.05 * hi
    parts, classes = meta_test["part"].to_numpy(), meta_test["angle_class"].to_numpy()
    for ax, (name, p) in zip(axes.flat, preds.items()):
        ax.plot([0, hi + pad], [0, hi + pad], color="#9a9a9a", lw=1, ls="--", zorder=1)
        for part, color in part_colors.items():
            for cls, _, marker in ANGLE_CLASSES:
                sel = (parts == part) & (classes == cls)
                ax.scatter(y_test[sel], p[sel], s=24, color=color, marker=marker, alpha=0.8, linewidths=0, zorder=2)
        ax.set_title(f"{name}  (test MAE {mean_absolute_error(y_test, p):.1f} cm)", fontsize=11)
        ax.set_xlabel("true distance to closest wall along the perpendicular (cm)")
        ax.set_ylabel("predicted (cm)")
        ax.set_xlim(0, hi + pad)
        ax.set_ylim(0, hi + pad)
        ax.set_aspect("equal")
        style(ax)
    handles = [plt.Line2D([], [], marker="s", ls="", color=c, markersize=8, label=part) for part, c in part_colors.items()]
    handles += [plt.Line2D([], [], marker=m, ls="", color="#555555", markersize=7, label=f"link ∠ wall {cls}")
                for cls, _, m in ANGLE_CLASSES if cls in set(classes)]
    axes.flat[ncols - 1].legend(handles=handles, title="part (dir-0, dir-1 region)", frameon=False, fontsize=8,
                         title_fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_errors(y_test, preds, baseline, meta_test, path, title, bin_cm=25):
    """As roomsweeps_wall_distance.plot_errors: cumulative |error| (with the GOAL_CM band), signed error per bin_cm bin
    of the true distance, and the MAE per hit wall and angle class, each against predicting the training mean.
    Also prints the numbers."""
    colors = dict(zip(preds, PART_COLORS))
    err = {name: p - y_test for name, p in preds.items()}
    base_err = baseline - y_test
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw={"width_ratios": [1, 1.15, 1.1]})

    # 1. cumulative |error|
    ax = axes[0]
    ax.axvspan(*GOAL_CM, color="#1baf7a", alpha=0.12, lw=0, zorder=0)
    ax.text(np.mean(GOAL_CM), 1.0, f"goal\n{GOAL_CM[0]}–{GOAL_CM[1]} cm", ha="center", va="top", fontsize=8,
            color="#4a4a4a")
    hi = max(np.abs(base_err).max(), *(np.abs(e).max() for e in err.values()))
    for name, e, color, ls in [("mean of train", base_err, BASELINE_COLOR, "--"),
                               *((n, e, colors[n], "-") for n, e in err.items())]:
        a = np.sort(np.abs(e))
        ax.step(np.r_[0, a], np.r_[0, np.arange(1, len(a) + 1) / len(a)], where="post", color=color, ls=ls, lw=2,
                label=f"{name}: {100 * (a <= GOAL_CM[1]).mean():.0f}% ≤ {GOAL_CM[1]} cm, median {np.median(a):.0f} cm")
    ax.set_xlim(0, hi * 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("absolute error (cm)")
    ax.set_ylabel("fraction of test links with at most this error")
    ax.set_title("Cumulative absolute error (left / higher is better)", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    # 2. signed error by true distance
    ax = axes[1]
    edges = np.arange(0, y_test.max() + bin_cm, bin_cm)
    b = np.digitize(y_test, edges) - 1
    used = [k for k in range(len(edges) - 1) if (b == k).sum() >= 3]
    centers = np.array([(edges[k] + edges[k + 1]) / 2 for k in used])
    ax.axhline(0, color="#4a4a4a", lw=1, zorder=1)
    ax.axhspan(-GOAL_CM[1], GOAL_CM[1], color="#1baf7a", alpha=0.12, lw=0, zorder=0)
    ax.plot(centers, [np.median(base_err[b == k]) for k in used], color=BASELINE_COLOR, ls="--", lw=2,
            label="mean of train (median)", zorder=2)
    width = 0.6 * bin_cm
    for i, (name, e) in enumerate(err.items()):
        x = centers + (i - (len(err) - 1) / 2) * width / max(len(err), 1)
        q = np.array([np.percentile(e[b == k], [25, 50, 75]) for k in used])
        ax.vlines(x, q[:, 0], q[:, 2], color=colors[name], lw=2, zorder=3)
        ax.plot(x, q[:, 1], "o", color=colors[name], ms=7, mec="white", mew=1.5, zorder=4,
                label=f"{name} (median, bar = middle 50 %)")
    ax.set_xticks(centers)
    ax.set_xticklabels([f"{edges[k]:.0f}–{edges[k + 1]:.0f}\n({(b == k).sum()})" for k in used], fontsize=8)
    ax.set_xlabel("true distance to closest wall along the perpendicular (cm), (number of test links)")
    ax.set_ylabel("predicted − true (cm)")
    ax.set_title("Signed error by true distance (a model that learned nothing follows the dashed line)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # 3. MAE per hit wall and angle class
    ax = axes[2]
    wall = meta_test["wall"].map(short_wall).to_numpy()
    classes = meta_test["angle_class"].to_numpy()
    class_order = [c for c, _, _ in ANGLE_CLASSES]
    rows = []
    for w in dict.fromkeys(wall):
        for c in (c for c in class_order if ((wall == w) & (classes == c)).any()):
            sel = (wall == w) & (classes == c)
            rows.append({"group": f"{w}, {c} ({sel.sum()})", "mean of train": np.abs(base_err[sel]).mean(),
                         **{name: np.abs(e[sel]).mean() for name, e in err.items()}})
    tab = pd.DataFrame(rows).set_index("group")
    y_pos = np.arange(len(tab))[::-1]
    h = 0.8 / max(len(err), 1)
    for i, name in enumerate(err):
        ax.barh(y_pos + (len(err) - 1) / 2 * h - i * h, tab[name], height=h * 0.85, color=colors[name], label=name,
                zorder=2)
    ax.scatter(tab["mean of train"], y_pos, marker="|", s=900, color="#4a4a4a", lw=2.5, zorder=3)
    ax.axvspan(*GOAL_CM, color="#1baf7a", alpha=0.12, lw=0, zorder=0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tab.index, fontsize=8)
    ax.set_xlabel("MAE (cm)")
    ax.set_title("MAE by hit wall and link ∠ wall (bar left of the tick = beats the mean)", fontsize=10)
    handles = ax.get_legend_handles_labels()[0] + [
        plt.Line2D([], [], marker="|", ls="", color="#4a4a4a", markersize=12, mew=2.5, label="mean of train")]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=len(handles))

    for ax in axes:
        style(ax)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print(f"\nerror distribution (test set; links within {GOAL_CM[1]} cm, links better than the mean of train):")
    print(pd.DataFrame({name: {f"≤ {GOAL_CM[1]} cm (%)": 100 * (np.abs(e) <= GOAL_CM[1]).mean(),
                               "median |error| (cm)": np.median(np.abs(e)),
                               "90th pct |error| (cm)": np.percentile(np.abs(e), 90),
                               "beats mean of train (%)": 100 * (np.abs(e) < np.abs(base_err)).mean()
                               if name != "mean of train" else np.nan}
                        for name, e in {"mean of train": base_err, **err}.items()}).T.round(1).to_string())
    print("\nMAE (cm) by hit wall and link ∠ wall (number of test links):")
    print(tab.round(1).to_string())


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--length-cm", default=None,
                    help="only links of these nominal length(s) in cm (TILE_CM × grid distance, ±1 cm), comma-separated, "
                         "e.g. 92 or 46,65,92 (65 = 1-tile diagonal); default: every length")
    ap.add_argument("--min-length-cm", type=float, default=None, help="shortest nominal link length (TILE_CM × grid distance)")
    ap.add_argument("--max-length-cm", type=float, default=None, help="longest nominal link length")
    ap.add_argument("--max-angle-deg", type=float, default=None,
                    help="only links within this angle of the wall their perpendicular hits (0 = parallel only)")
    ap.add_argument("--freq-min", type=float, default=FREQ_RANGE[0], help="MHz, inclusive")
    ap.add_argument("--freq-max", type=float, default=FREQ_RANGE[1], help="MHz, inclusive")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attn", action=argparse.BooleanOptionalAction, default=True,
                    help="use α̂ as features alongside θ̂ (--no-attn: phase only)")
    ap.add_argument("--zero-start", action="store_true",
                    help="shift each run's unwrapped θ̂ so it is 0 at the lowest frequency")
    ap.add_argument("--unwrap", action=argparse.BooleanOptionalAction, default=True,
                    help="unwrap θ̂ along frequency (--no-unwrap: raw θ̂ in [0, π))")
    ap.add_argument("--max-wall-cm", type=float, default=None,
                    help="ignore links whose perpendicular hits the closest wall more than this many cm away")
    ap.add_argument("--dedup", action="store_true",
                    help="keep each label pair once, from the first experiment that measured it")
    ap.add_argument("--loo", action="store_true",
                    help="leave one experiment out: train on the other experiments, test on it, for every experiment")
    ap.add_argument("--loo-dedup", action=argparse.BooleanOptionalAction, default=True,
                    help="with --loo, drop the training samples of every label pair the held-out experiment measured "
                         "(--no-loo-dedup: keep them)")
    ap.add_argument("--rel-pos", action="store_true",
                    help="add the relative tag location as features: the link's lower-label tag at (0, 0), the other "
                         "tag's (x, y) relative to it in cm")
    ap.add_argument("--nets", action=argparse.BooleanOptionalAction, default=True,
                    help="also train a transformer and a residual CNN from scratch (--no-nets: SVR / MLP only)")
    ap.add_argument("--tf-epochs", type=int, default=100)
    ap.add_argument("--tf-lr", type=float, default=1e-3, help="peak transformer learning rate")
    ap.add_argument("--rescnn-epochs", type=int, default=60)
    ap.add_argument("--rescnn-lr", type=float, default=1e-3, help="peak ResCNN learning rate")
    ap.add_argument("--batch-size", type=int, default=32, help="transformer and ResCNN batch size")
    ap.add_argument("--weight-decay", type=float, default=1e-2, help="transformer and ResCNN weight decay")
    ap.add_argument("--source", choices=["all", "real", "extended"], default="all",
                    help="experiments to use: the 17 real layouts, the extended sweep, or both")
    ap.add_argument("--exciter", default="0",
                    help="exciter index whose CSV is read (one run), or 'runs': all exciters as runs (median over them)")
    ap.add_argument("--phase-noise", metavar="JSON", default=None,
                    help="add zero-mean normal noise to the phase (training and test data, see --noise-on): JSON "
                         "{\"<freq MHz>\": sd_deg, ..., optional \"default\": sd_deg}, e.g. "
                         "{\"775\": 3.0, \"785\": 2.5, \"default\": 2.0}")
    ap.add_argument("--phase-noise-level", choices=["unidirectional", "bidirectional"], default="unidirectional",
                    help="unidirectional (default): noise on every Rx/Tx phase measurement before θ̂ = (Θ̂1 + Θ̂2)/2 "
                         "(so θ̂ gets ≈ sd/√2); bidirectional: noise on θ̂ itself")
    ap.add_argument("--attn-noise", metavar="JSON", default=None,
                    help="add multiplicative noise to the attenuation (training and test data, see --noise-on): JSON {\"<freq MHz>\": sd_percent, ..., optional "
                         "\"default\": sd_percent}; each value is multiplied by exp(N(0, sd/100))")
    ap.add_argument("--attn-noise-level", choices=["unidirectional", "bidirectional"], default="unidirectional",
                    help="unidirectional (default): noise on every Rx/Tx V and β before α̂ = ½ (β1/V2 + β2/V1) "
                         "(α̂ gets ≈ sd %%); bidirectional: noise on α̂ itself")
    ap.add_argument("--noise-on", "--phase-noise-on", dest="noise_on", choices=["train", "all"], default="all",
                    help="all (default): the training and the test samples are both noisy, each their own independent "
                         "draw; train: only the training samples are noisy, the test set stays clean")
    ap.add_argument("--noise-copies", "--phase-noise-copies", dest="noise_copies", type=int, default=1,
                    help="independent noisy draws of every training sample (augmentation; default 1)")
    ap.add_argument("--noise-seed", "--phase-noise-seed", dest="noise_seed", type=int, default=None,
                    help="noise RNG seed (default: --seed)")
    sim.add_data_version_arg(ap)
    args = ap.parse_args()
    sim.set_data_version(args.data_version)
    given = [a.split("=")[0] for a in sys.argv[1:]]
    if args.phase_noise is None and "--phase-noise-level" in given:
        ap.error("--phase-noise-level needs --phase-noise JSON")
    if args.attn_noise is None and "--attn-noise-level" in given:
        ap.error("--attn-noise-level needs --attn-noise JSON")
    if args.phase_noise is None and args.attn_noise is None and any(
            a in given for a in ("--noise-on", "--noise-copies", "--noise-seed", "--phase-noise-on",
                                 "--phase-noise-copies", "--phase-noise-seed")):
        ap.error("--noise-on / --noise-copies / --noise-seed need --phase-noise or --attn-noise")
    if args.attn_noise and not args.attn:
        ap.error("--attn-noise has no effect with --no-attn (α̂ isn't a feature)")
    if args.noise_copies < 1:
        ap.error("--noise-copies must be >= 1")
    global EXCITER
    EXCITER = sim.parse_exciter(args.exciter)
    if args.zero_start and not args.unwrap:
        ap.error("--zero-start only works with unwrapped phase (drop --no-unwrap)")

    lengths = None if args.length_cm is None else [float(x) for x in args.length_cm.split(",")]

    positions = all_positions(args.source)
    exps = [e for e in positions if has_experiment(e)]
    n_real = sum(positions[e]["source"].iloc[0] == "real" for e in exps)
    print(f"simulated experiments ({SIM_DIR.relative_to(ROOT)}): {len(exps)} ({n_real} real layouts, "
          f"{len(exps) - n_real} extended); exciter {EXCITER}; data version {args.data_version}")

    walls = find_walls()
    print(f"walls (distance from the outermost grid points, cols {C_MIN}…{C_MAX}, rows {R_MIN + 1}…{R_MAX + 1}):")
    for name, w in walls.items():
        far = min(wall_distance_cm(grid_xy(c, r), w) for c in (C_MIN, C_MAX) for r in (R_MIN, R_MAX))
        print(f"  {name:<36} {far:6.1f} cm")

    links = all_links(positions, exps, walls, args.min_length_cm, args.max_length_cm, args.max_angle_deg, args.dedup,
                      args.max_wall_cm, lengths)
    if links.empty:
        raise SystemExit("no links match --length-cm, --min/--max-length-cm, --max-angle-deg, --max-wall-cm")
    print(f"\n{len(links)} links ({links.groupby(['label_a', 'label_b']).ngroups} label pairs), nominal length "
          f"{links.length_cm.min():.0f}–{links.length_cm.max():.0f} cm "
          f"({links.scan_length_cm.min():.0f}–{links.scan_length_cm.max():.0f} cm true length)")
    links["wall_short"] = links["wall"].map(short_wall)
    print(links.groupby(["wall_short", "angle_class"]).agg(
        links=("exp", "size"), min_cm=("wall_cm", "min"), max_cm=("wall_cm", "max"),
        mean_extra_cm=("wall_cm", lambda s: (s - links.loc[s.index, "wall_perp_cm"]).mean())).round(1).to_string())
    print("(mean_extra_cm: how much longer the perpendicular ray is than the midpoint's perpendicular distance from the wall)")
    links = links.drop(columns="wall_short")

    OUT_DIR.mkdir(exist_ok=True)
    tag = ("all" if args.min_length_cm is None and args.max_length_cm is None
           else f"{args.min_length_cm or 0:g}-{args.max_length_cm or 'inf'}cm") \
        + ("_len" + "-".join(f"{l:g}" for l in lengths) + "cm" if lengths is not None else "") \
        + (f"_max{args.max_angle_deg:g}deg" if args.max_angle_deg is not None else "") \
        + ("" if args.attn else "_phase_only") + ("_zero_start" if args.zero_start else "") \
        + ("" if args.unwrap else "_no_unwrap") + ("_dedup" if args.dedup else "") \
        + ("_loo" + ("-dedup" if args.loo_dedup else "") if args.loo else "") \
        + (f"_max{args.max_wall_cm:g}cm" if args.max_wall_cm is not None else "") \
        + ("_relpos" if args.rel_pos else "")
    tag += f"_{args.source}_exc{EXCITER}" + sim.version_tag()
    noisy = bool(args.phase_noise or args.attn_noise)
    if args.phase_noise:
        tag += f"_pnoise-{Path(args.phase_noise).stem}" + ("-bidir" if args.phase_noise_level == "bidirectional" else "")
    if args.attn_noise:
        tag += f"_anoise-{Path(args.attn_noise).stem}" + ("-bidir" if args.attn_noise_level == "bidirectional" else "")
    if noisy:
        tag += ("-trainonly" if args.noise_on == "train" else "") \
            + (f"-x{args.noise_copies}" if args.noise_copies > 1 else "") \
            + (f"-s{args.noise_seed}" if args.noise_seed is not None else "")
    plot_geometry(links, walls, OUT_DIR / f"geometry_{tag}.png")

    print("\nloading θ̂, α̂ …")
    raw = {e: sim.load_unidirectional(e, EXCITER) for e in exps}
    bidir = {e: sim.bidirectional(raw[e]) for e in exps}
    X, y, meta, freqs = build_dataset(links, bidir, (args.freq_min, args.freq_max), args.attn, args.zero_start, args.unwrap)
    if args.rel_pos:
        X = np.hstack([X, meta[REL_POS_COLS].to_numpy(float)])

    fit_fn = make_fit_fn(args, freqs)
    if noisy:
        seed = args.seed if args.noise_seed is None else args.noise_seed
        all_freqs = pd.concat(raw.values())["Frequency (MHz)"].unique()
        phase = attn = None
        if args.phase_noise:     # its own stream (as before --attn-noise existed), so attenuation noise doesn't move it
            sd_map = noise_sd_map(all_freqs, *load_noise_json(args.phase_noise), args.phase_noise)
            phase = (sd_map, args.phase_noise_level, np.random.default_rng(seed))
            print(f"phase noise ({args.phase_noise}, {args.phase_noise_level}): sd per freq in band (deg) "
                  + ", ".join(f"{f:g}: {sd_map[float(f)]:g}" for f in freqs))
        if args.attn_noise:
            sd_map_a = noise_sd_map(all_freqs, *load_noise_json(args.attn_noise), args.attn_noise)
            attn = (sd_map_a, args.attn_noise_level, np.random.default_rng([seed, 1]))
            print(f"attenuation noise ({args.attn_noise}, {args.attn_noise_level}): sd per freq in band (%) "
                  + ", ".join(f"{f:g}: {sd_map_a[float(f)]:g}" for f in freqs))
        n_draws = args.noise_copies + (args.noise_on == "all")
        print(f"  {args.noise_copies} noisy cop{'y' if args.noise_copies == 1 else 'ies'} of the training data"
              + ("; test set noisy too (own draw)" if args.noise_on == "all" else "; test set clean"))
        draws = []
        for k in range(n_draws):
            bn = {e: noisy_bidir(raw[e], phase, attn) for e in exps}
            Xk, yk, mk, _ = build_dataset(links, bn, (args.freq_min, args.freq_max), args.attn, args.zero_start,
                                          args.unwrap)
            assert len(Xk) == len(X) and np.array_equal(yk, y), "noisy dataset doesn't line up with the clean one"
            if args.rel_pos:
                Xk = np.hstack([Xk, mk[REL_POS_COLS].to_numpy(float)])
            draws.append(Xk)
        nf = len(freqs)
        if phase:   # realised noise on the θ̂ features (wrapped to ±90°, so unwrapping slips don't count)
            d = np.rad2deg((draws[0][:, :nf] - X[:, :nf] + np.pi / 2) % np.pi - np.pi / 2)
            slips = np.mean(np.abs(np.round((draws[0][:, :nf] - X[:, :nf]) / np.pi)) > 0)
            print("  realised θ̂ noise sd per freq (deg): " + ", ".join(f"{f:g}: {s:.1f}" for f, s in zip(freqs, d.std(0)))
                  + f"; {100 * slips:.1f}% of θ̂ values moved to another π branch by the unwrap")
        if attn:    # realised relative noise on the α̂ features, as the sd of log(noisy / clean) in percent
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.log(draws[0][:, nf:2 * nf] / X[:, nf:2 * nf])
            r = np.where(np.isfinite(r), r, np.nan)
            print("  realised α̂ noise sd per freq (%): "
                  + ", ".join(f"{f:g}: {100 * s:.1f}" for f, s in zip(freqs, np.nanstd(r, axis=0))))
        X_test = draws.pop() if args.noise_on == "all" else X
        fit_fn = with_noisy_training(fit_fn, draws, X_test)
    feat = f"θ̂{'' if args.unwrap else ' (wrapped)'}{' (start at 0)' if args.zero_start else ''}{' + α̂' if args.attn else ''}" \
        + (" + rel. tag pos" if args.rel_pos else "") \
        + (" [" + ", ".join(([f"phase noise {Path(args.phase_noise).name}"] if args.phase_noise else [])
                            + ([f"attn noise {Path(args.attn_noise).name}"] if args.attn_noise else [])
                            + ["train + test" if args.noise_on == "all" else "train only"]) + "]" if noisy else "")
    print(f"{len(X)} samples (one per link and experiment, median over {meta.n_runs.min()}–{meta.n_runs.max()} runs), "
          f"{X.shape[1]} features: {feat} at {len(freqs)} freqs {freqs.min()}–{freqs.max()} MHz")

    fit_fn, leak = with_leak_guard(fit_fn, meta, args.loo, args.loo_dedup)
    if not args.loo:
        print("NOTE: random split (no --loo): test links share experiments, and so exciters, with training links; "
              "use --loo to hold out whole experiments")
    te, preds = evaluate(X, y, meta, args.train_frac, args.seed, args.loo, fit_fn,
                         loo_dedup=args.loo_dedup, keep_mean=True)
    print(f"leak check passed for {leak['folds']} fold(s): "
          + ("no held-out experiment or exciter data in training"
             + ("" if args.loo_dedup else f", but {leak['train rows of a test pair']} training rows re-measure a "
                                          "held-out label pair (--no-loo-dedup)") if args.loo
             else "no test label pair in training"))
    baseline = preds.pop("mean of train")

    out = meta.iloc[te].reset_index(drop=True).assign(**{f"pred_{k}": v for k, v in preds.items()})
    out.to_csv(OUT_DIR / f"test_predictions_{tag}.csv", index=False)
    plot_predictions(y[te], preds, meta.iloc[te], OUT_DIR / f"pred_vs_true_{tag}.png",
                     f"all links ({tag}), {feat}: distance to closest wall along the perpendicular (test set)")
    plot_errors(y[te], preds, baseline, meta.iloc[te], OUT_DIR / f"errors_{tag}.png",
                f"all links ({tag}), {feat}"
                f"{' (leave one experiment out' + (', held-out pairs dropped from training)' if args.loo_dedup else ')') if args.loo else ''}"
                ": error distribution (test set)")
    print(f"\nwrote {(OUT_DIR / f'geometry_{tag}.png').relative_to(ROOT)}, "
          f"{(OUT_DIR / f'test_predictions_{tag}.csv').relative_to(ROOT)}, "
          f"{(OUT_DIR / f'pred_vs_true_{tag}.png').relative_to(ROOT)}, {(OUT_DIR / f'errors_{tag}.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
