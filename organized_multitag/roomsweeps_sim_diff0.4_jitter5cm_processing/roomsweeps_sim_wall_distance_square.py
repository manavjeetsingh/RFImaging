"""Simulated room sweeps: roomsweeps_processing/roomsweeps_wall_distance_square.py on the simulated data of this folder
(roomsweeps_sim_common.SIM_DIR, from T2TSionnaSim/datagen_realistic/roomsweepTagDatagen.py, ExpRoom).

Predicts the distance from the centre of a fixed square of 4 tags to the closest wall, from the phase and attenuation
of the 6 links between them:

    (c, r) ── (c + k, r)
      │    ╲ ╱    │           k = --square-tiles (default 1: one tile, 46 cm sides, 65 cm diagonals)
      │    ╱ ╲    │           4 sides + 2 diagonals = 6 links
    (c, r + k) ── (c + k, r + k)

    C = mean of the 4 nominal grid points,   target = min over the four walls of the perpendicular distance from C (cm)

Features and models (SVR, DeepSets MLP, ResCNN, hierarchical transformer) are those of
roomsweeps_processing/roomsweeps_wall_distance_multitag.py. The data layer (experiments, grid, walls, θ̂ / α̂, --source,
--exciter, --data-version) is that of roomsweeps_sim_wall_distance_multitag.py. Differences to the real square script:

- θ̂ is never unwrapped: it stays wrapped in [0, π) and is used as it is (the multitag scripts' --no-unwrap), so the
  tokens are [θ̂, log α̂ minus its band mean] and the only per-link global is the band mean of log α̂ (none with
  --no-attn). There is no --unwrap option.
- noise (--phase-noise / --attn-noise JSON, off by default; as in roomsweeps_sim_wall_distance_multitag.py): phase noise
  is zero-mean normal with a per-frequency sd in degrees, attenuation noise multiplies by exp(N(0, sd/100)) with sd in
  percent; by default on every unidirectional Rx/Tx row before bidirectional() (--*-noise-level bidirectional: on θ̂ /
  α̂ themselves). Noise is drawn per link, so every square containing a link sees the same noisy copy of it.
  --noise-copies N trains on N independent noisy draws of every training square; the test squares get their own draw
  (--noise-on train: they stay clean). Splits and the purge are made on the clean squares.
- purge (--purge-by): physical (default) identifies a link by the traced (jittered) positions of its two tags, nominal
  by its grid-point pair (drops every other experiment's copy of a test grid-point pair).
- evaluation (--eval):
    loo    leave one group out, for each scheme in --loo (as the real script):
             experiment  all squares of one experiment
             square      all measurements of one square position (col, row) on the floor, across experiments
             column      all squares whose left column is that grid column
             row         all squares whose top row is that grid row
             wall        all squares whose closest wall is that wall
    split  one training run, tested on held-out groups of --split-by (a scheme above, default experiment): a random
           --test-frac of the groups (default 0.2, by --seed) or the list --test-groups. --test-frac 0 trains on every
           square with no test set. Every trained network is saved to
           roomsweeps_sim_wall_distance_square_out/model_<net>_<tag>.pt (mt.load_net(path) -> (model, norm, checkpoint)),
           usable as --pretrained of roomsweeps_processing/roomsweeps_wall_distance_multitag.py --n-tags 4 --no-unwrap.
  In both, training squares that contain a link of a test square are dropped (--no-purge: kept).

    python roomsweeps_sim_wall_distance_square.py                                    # unit squares, all LOO schemes
    python roomsweeps_sim_wall_distance_square.py --loo experiment --max-folds 10
    python roomsweeps_sim_wall_distance_square.py --eval split --models transformer  # 20% of experiments held out
    python roomsweeps_sim_wall_distance_square.py --eval split --split-by column --test-groups 3,7
    python roomsweeps_sim_wall_distance_square.py --eval split --test-frac 0 --models transformer   # train on all
    python roomsweeps_sim_wall_distance_square.py --eval split --models transformer \\
        --phase-noise phase_noise_1.json --attn-noise attn_noise_1.json --noise-copies 3
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "roomsweeps_processing"))   # roomsweeps_wall_distance, roomsweeps_wall_distance_multitag
sys.path.insert(0, str(HERE))                                     # this folder's roomsweeps_sim_common

import roomsweeps_sim_common as sim                                # noqa: E402
import roomsweeps_sim_wall_distance_multitag as smt                # noqa: E402  (also points mt at the simulated grid)
import roomsweeps_wall_distance_multitag as mt                     # noqa: E402
from roomsweeps_wall_distance import FREQ_RANGE, GOAL_CM, metrics, wall_distance_cm  # noqa: E402

ROOT = sim.ROOT
OUT_DIR = HERE / "roomsweeps_sim_wall_distance_square_out"
N_TAGS = 4
UNWRAP = False
SCHEMES = {"experiment": "experiment", "square": "square position", "column": "grid column", "row": "grid row",
           "wall": "closest wall"}
SCHEME_COLUMN = {"experiment": "exp", "square": "square", "column": "col", "row": "row", "wall": "wall"}


def build_square_clusters(positions, exps, walls, link_index, k):
    """Every k × k tile square whose 4 corners hold a tag and whose 6 links are measured: (meta frame,
    link indices (N, 6), grid-point-pair ids (N, 6)). The links of a square are in the order of itertools.combinations
    over its tags sorted by tag number, as in mt.build_clusters."""
    meta, idx, pairs, pair_id = [], [], [], {}
    for exp in exps:
        pos = positions[exp]
        tag_at = {sim.label_grid(pos.loc[t, "label"]): t for t in pos.index}      # (col, row) -> tag
        for (c, r) in sorted(tag_at):
            corners = [(c, r), (c + k, r), (c, r + k), (c + k, r + k)]
            if not all(g in tag_at for g in corners):
                continue
            tags = sorted(tag_at[g] for g in corners)
            links = [link_index.get((exp, a, b)) for a, b in itertools.combinations(tags, 2)]
            if any(l is None for l in links):
                print(f"  exp {exp}: square at col {c}, row {r} skipped, a link was not measured")
                continue
            labels = [int(pos.loc[t, "label"]) for t in tags]
            centroid = np.mean([sim.grid_xy(*g) for g in corners], axis=0)
            dists = {name: wall_distance_cm(centroid, w) for name, w in walls.items()}
            wall = min(dists, key=dists.get)
            meta.append({"exp": exp, "tags": "-".join(map(str, tags)), "labels": "-".join(map(str, labels)),
                         "square": f"{c},{r}", "col": c, "row": r, "span_cm": sim.TILE_CM * k * np.sqrt(2),
                         "centroid_x": centroid[0], "centroid_y": centroid[1],
                         "wall": wall.split(" (", 1)[0], "wall_cm": dists[wall]})
            idx.append(links)
            pairs.append([pair_id.setdefault(tuple(sorted((labels[i], labels[j]))), len(pair_id))
                          for i, j in itertools.combinations(range(N_TAGS), 2)])
    return pd.DataFrame(meta), np.array(idx), np.array(pairs)


def fit_svr(tok, glob, idx, ctx, y, tr, te):
    """mt.fit_svr, also with no test squares."""
    if len(te):
        return mt.fit_svr(tok, glob, idx, ctx, y, tr, te)
    p_tr = mt.fit_svr(tok, glob, idx, ctx, y, tr, tr)[0]
    return np.empty(0), p_tr


def run_fold(tok, glob, idx, ctx, pairs, y, n, te, relation, args, device, train_blocks, keep=False):
    """Train every model on the squares outside te (purged) and predict te: (table row, {model: (p_te, p_train)} or
    None if fewer than 2 training squares are left, {network key: (model, norm)} with keep). te are rows of the first
    n (clean) squares; idx, ctx, y may hold train_blocks noisy copies after them (see mt.training_rows)."""
    tr = np.setdiff1d(np.arange(n), te)
    n_before = len(tr)
    if args.purge and len(te):
        tr = mt.purged(tr, te, pairs)
    row = {"test clusters": len(te), "train clusters": len(tr), "purged": n_before - len(tr)}
    if len(tr) < 2:
        return row, None, {}
    trf = mt.training_rows(tr, n, train_blocks)
    preds = {"mean of train": (np.full(len(te), y[trf].mean()), np.full(len(trf), y[trf].mean()))}
    nets = {}
    for key in args.model_keys:
        if key == "svr":
            preds[mt.MODEL_NAMES[key]] = fit_svr(tok, glob, idx, ctx, y, trf, te)
        elif keep:
            p_te, p_tr, nets[key] = mt.fit_net(key, tok, glob, idx, ctx, y, trf, te, relation, args, device, keep=True)
            preds[mt.MODEL_NAMES[key]] = p_te, p_tr
        else:
            preds[mt.MODEL_NAMES[key]] = mt.fit_net(key, tok, glob, idx, ctx, y, trf, te, relation, args, device)
    for name, (p_te, p_tr) in preds.items():
        row[f"{name} MAE"] = mean_absolute_error(y[te], p_te) if len(te) else np.nan
        row[f"{name} train MAE"] = mean_absolute_error(y[trf], p_tr)
    return row, preds, nets


def leave_one_group_out(tok, glob, idx, ctx, pairs, y, groups, relation, args, device, train_blocks):
    """Hold out each value of groups (one per clean square) in turn: ({model: pooled held-out predictions} including
    "mean of train", per-fold table)."""
    n = len(groups)
    pooled, table = {}, []
    for value in list(dict.fromkeys(groups))[:args.max_folds]:
        t0 = time.time()
        te = np.flatnonzero(groups == value)
        row, preds, _ = run_fold(tok, glob, idx, ctx, pairs, y, n, te, relation, args, device, train_blocks)
        if preds is None:
            print(f"{value!s:>8}  skipped: {row['train clusters']} training squares left after purging", flush=True)
            continue
        for name, (p_te, _) in preds.items():
            pooled.setdefault(name, np.full(n, np.nan))[te] = p_te
        table.append({"held out": value, **row})
        scores = "  ".join(f"{name}: {row[f'{name} MAE']:.1f}" for name in preds)
        print(f"{value!s:>8}  train {row['train clusters']:4d} ({row['purged']} purged)  test {len(te):3d}  MAE (cm)  "
              f"{scores}  [{time.time() - t0:.0f} s]", flush=True)
    return pooled, (pd.DataFrame(table).set_index("held out") if table else pd.DataFrame())


def test_groups(groups, args):
    """Held-out values of --split-by: --test-groups, else a random --test-frac of the groups."""
    values = list(dict.fromkeys(groups))
    if args.test_groups:
        test = [g.strip() for g in args.test_groups.split(";" if args.split_by == "square" else ",") if g.strip()]
        if unknown := set(test) - set(values):
            raise SystemExit(f"--test-groups not among the {SCHEMES[args.split_by]} values with squares: "
                             f"{', '.join(sorted(unknown))}")
        return test
    n = 0 if args.test_frac <= 0 else max(1, round(args.test_frac * len(values)))
    rng = np.random.default_rng(args.seed)
    return [values[i] for i in sorted(rng.choice(len(values), n, replace=False))]


def summarize(y, pooled, table):
    """Metrics of the pooled held-out predictions: (summary frame, done mask, y_done, preds)."""
    done = ~np.isnan(pooled["mean of train"])
    y_done, preds = y[done], {name: p[done] for name, p in pooled.items()}
    summary = pd.DataFrame({name: {**metrics(y_done, p),
                                   f"≤ {GOAL_CM[1]} cm (%)": 100 * (np.abs(p - y_done) <= GOAL_CM[1]).mean(),
                                   "median |error| (cm)": np.median(np.abs(p - y_done)),
                                   "mean train MAE (cm)": table[f"{name} train MAE"].mean()}
                            for name, p in preds.items()}).T
    return summary, done, y_done, preds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--square-tiles", type=int, default=1, help="side of the square in floor tiles")
    ap.add_argument("--models", default="svr,mlp,rescnn,transformer", help="comma-separated: svr, mlp, rescnn, transformer")
    ap.add_argument("--freq-min", type=float, default=FREQ_RANGE[0], help="MHz, inclusive")
    ap.add_argument("--freq-max", type=float, default=FREQ_RANGE[1], help="MHz, inclusive")
    ap.add_argument("--attn", action=argparse.BooleanOptionalAction, default=True,
                    help="use α̂ as features alongside θ̂ (--no-attn: phase only)")
    ap.add_argument("--eval", choices=["loo", "split"], default="loo",
                    help="leave one group out for each --loo scheme, or one train/test split by --split-by")
    ap.add_argument("--loo", default=",".join(SCHEMES),
                    help="loo: comma-separated leave-one-out schemes: " + ", ".join(SCHEMES))
    ap.add_argument("--max-folds", type=int, default=None, help="loo: only hold out the first this many groups of each scheme")
    ap.add_argument("--split-by", choices=list(SCHEMES), default="experiment",
                    help="split: what the held-out test groups are (default: experiments)")
    ap.add_argument("--test-frac", type=float, default=0.2,
                    help="split: fraction of the --split-by groups held out at random (0: train on all, no test)")
    ap.add_argument("--test-groups", default=None,
                    help="split: comma-separated --split-by values to hold out (squares as 'col,row' separated by ';')")
    ap.add_argument("--purge", action=argparse.BooleanOptionalAction, default=True,
                    help="drop training squares containing a link of the test squares (see --purge-by)")
    ap.add_argument("--purge-by", choices=["physical", "nominal"], default="physical",
                    help="what makes two links the same: the traced (jittered) positions of their tags, or their "
                         "grid-point (label) pair")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mlp-epochs", type=int, default=100)
    ap.add_argument("--mlp-lr", type=float, default=1e-3)
    ap.add_argument("--rescnn-epochs", type=int, default=60)
    ap.add_argument("--rescnn-lr", type=float, default=1e-3)
    ap.add_argument("--tf-epochs", type=int, default=60)
    ap.add_argument("--tf-lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--device", default=None, help="torch device (default: cuda, else mps, else cpu)")
    ap.add_argument("--source", choices=["all", "real", "extended"], default="all",
                    help="experiments to use: the 17 real layouts, the extended sweep, or both")
    ap.add_argument("--exciter", default="0",
                    help="exciter index whose CSV is read (one run), or 'runs': all exciters as runs (median over them)")
    ap.add_argument("--phase-noise", metavar="JSON", default=None,
                    help="add zero-mean normal noise to the phase: JSON {\"<freq MHz>\": sd_deg, ..., optional "
                         "\"default\": sd_deg}, e.g. phase_noise_1.json")
    ap.add_argument("--phase-noise-level", choices=["unidirectional", "bidirectional"], default="unidirectional",
                    help="unidirectional (default): noise on every Rx/Tx phase before θ̂ = (Θ̂1 + Θ̂2)/2 (θ̂ gets "
                         "≈ sd/√2); bidirectional: noise on θ̂ itself")
    ap.add_argument("--attn-noise", metavar="JSON", default=None,
                    help="multiply the attenuation by exp(N(0, sd/100)): JSON {\"<freq MHz>\": sd_percent, ..., "
                         "optional \"default\": sd_percent}, e.g. attn_noise_1.json")
    ap.add_argument("--attn-noise-level", choices=["unidirectional", "bidirectional"], default="unidirectional",
                    help="unidirectional (default): noise on every Rx/Tx V and β before α̂ = ½ (β1/V2 + β2/V1) "
                         "(α̂ gets ≈ sd %%); bidirectional: noise on α̂ itself")
    ap.add_argument("--noise-on", choices=["train", "all"], default="all",
                    help="all (default): training and test squares both noisy, independent draws; train: test clean")
    ap.add_argument("--noise-copies", type=int, default=1,
                    help="independent noisy draws of every training square (augmentation; default 1)")
    ap.add_argument("--noise-seed", type=int, default=None, help="noise RNG seed (default: --seed)")
    sim.add_data_version_arg(ap)
    args = ap.parse_args()
    args.unwrap, args.rel_pos = UNWRAP, False      # fixed; kept in args for smt.noisy_link_draws and saved checkpoints
    noisy = bool(args.phase_noise or args.attn_noise)
    given = [a.split("=")[0] for a in sys.argv[1:]]
    if args.phase_noise is None and "--phase-noise-level" in given:
        ap.error("--phase-noise-level needs --phase-noise JSON")
    if args.attn_noise is None and "--attn-noise-level" in given:
        ap.error("--attn-noise-level needs --attn-noise JSON")
    if not noisy and any(a in given for a in ("--noise-on", "--noise-copies", "--noise-seed")):
        ap.error("--noise-on / --noise-copies / --noise-seed need --phase-noise or --attn-noise")
    if args.attn_noise and not args.attn:
        ap.error("--attn-noise has no effect with --no-attn (α̂ isn't a feature)")
    if args.noise_copies < 1:
        ap.error("--noise-copies must be >= 1")
    if args.square_tiles < 1:
        ap.error("--square-tiles must be at least 1")
    if args.eval == "loo" and any(a in given for a in ("--split-by", "--test-frac", "--test-groups")):
        ap.error("--split-by / --test-frac / --test-groups need --eval split")
    if args.eval == "split" and any(a in given for a in ("--loo", "--max-folds")):
        ap.error("--loo / --max-folds need --eval loo")
    args.model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    if unknown := set(args.model_keys) - set(mt.MODEL_NAMES):
        ap.error(f"unknown models: {', '.join(sorted(unknown))}")
    args.loo_keys = [m.strip() for m in args.loo.split(",") if m.strip()]
    if unknown := set(args.loo_keys) - set(SCHEMES):
        ap.error(f"unknown --loo schemes: {', '.join(sorted(unknown))}")
    sim.set_data_version(args.data_version)
    exciter = sim.parse_exciter(args.exciter)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu"))
    k = args.square_tiles

    positions = sim.all_positions(args.source)
    exps = [e for e in positions if sim.has_experiment(e, exciter)]
    n_real = sum(positions[e]["source"].iloc[0] == "real" for e in exps)
    walls = sim.find_walls()
    print(f"simulated experiments ({sim.SIM_DIR.relative_to(ROOT)}): {len(exps)} ({n_real} real layouts, "
          f"{len(exps) - n_real} extended); exciter {exciter}; data version {args.data_version}; θ̂ wrapped "
          f"(no unwrap)\nloading θ̂, α̂ …", flush=True)
    raw = {e: sim.load_unidirectional(e, exciter) for e in exps}
    bidir = {e: sim.bidirectional(raw[e]) for e in exps}
    link_index, th, al, freqs = mt.load_links(positions, exps, bidir, (args.freq_min, args.freq_max), UNWRAP)
    tok, glob = mt.link_features(th, al, freqs, args.attn, UNWRAP)

    meta, idx, pairs = build_square_clusters(positions, exps, walls, link_index, k)
    if meta.empty:
        raise SystemExit(f"no complete {k} × {k} tile squares of tags found")
    n = len(meta)
    y = meta["wall_cm"].to_numpy()
    ctx = np.zeros((n, 0))
    if args.purge_by == "physical":
        pairs = smt.physical_pairs(link_index, idx)
    print(f"{n} squares of {k} × {k} tiles ({sim.TILE_CM * k:.0f} cm sides, {idx.shape[1]} links each), "
          f"{meta.labels.nunique()} distinct label sets, per experiment {meta.exp.value_counts().min()}–"
          f"{meta.exp.value_counts().max()}; {len(freqs)} freqs {freqs.min()}–{freqs.max()} MHz; device {device}")
    print(f"target: {y.min():.0f}–{y.max():.0f} cm, mean {y.mean():.0f}, std {y.std():.0f}; closest wall: "
          f"{meta.wall.value_counts().to_dict()}\n", flush=True)

    # squares as blocks of n rows over blocks of len(tok) links: block 0 the test data (clean, or its own noisy draw),
    # blocks 1 … --noise-copies the noisy training copies (see mt.training_rows); no noise: block 0 only
    train_blocks = 0
    if noisy:
        draws = smt.noisy_link_draws(raw, positions, exps, link_index, th, al, freqs, args)
        blocks = [draws.pop() if args.noise_on == "all" else (tok, glob)] + draws
        train_blocks, n_links = len(draws), len(tok)
        tok = np.concatenate([b[0] for b in blocks])
        glob = np.concatenate([b[1] for b in blocks])
        idx = np.concatenate([idx + b * n_links for b in range(len(blocks))])
        ctx, y_fit = np.tile(ctx, (len(blocks), 1)), np.tile(y, len(blocks))
        print()
    else:
        y_fit = y
    del raw, bidir

    relation = mt.shared_tag_matrix(N_TAGS).to(device)
    OUT_DIR.mkdir(exist_ok=True)
    base = f"square{k}x{k}" + ("" if args.attn else "_phase_only") + ("" if args.purge else "_no_purge") \
        + ("" if args.purge_by == "physical" else "_purgenominal") + f"_{args.source}_exc{exciter}" + sim.version_tag()
    if args.phase_noise:
        base += f"_pnoise-{Path(args.phase_noise).stem}" + ("-bidir" if args.phase_noise_level == "bidirectional" else "")
    if args.attn_noise:
        base += f"_anoise-{Path(args.attn_noise).stem}" + ("-bidir" if args.attn_noise_level == "bidirectional" else "")
    if noisy:
        base += ("-trainonly" if args.noise_on == "train" else "") \
            + (f"-x{args.noise_copies}" if args.noise_copies > 1 else "") \
            + (f"-s{args.noise_seed}" if args.noise_seed is not None else "")
    title0 = f"sim {sim.SIM_DIR.name} ({args.source}, exciter {exciter}): 4 tags on a {k} × {k} tile square, " \
             f"{idx.shape[1]} links, θ̂ wrapped" \
             + (" [" + ", ".join(([f"phase noise {Path(args.phase_noise).name}"] if args.phase_noise else [])
                                 + ([f"attn noise {Path(args.attn_noise).name}"] if args.attn_noise else [])
                                 + [f"x{args.noise_copies}", "train + test" if args.noise_on == "all" else "train only"])
                + "]" if noisy else "")
    per_fold = lambda s: f"{s.min()}" if s.min() == s.max() else f"{s.min()}–{s.max()} (mean {s.mean():.0f})"

    def write_outputs(tag, title, summary, done, y_done, preds, table):
        OUT_DIR.mkdir(parents=True, exist_ok=True)      # again here: the folder may have been removed during training
        meta[done].reset_index(drop=True).assign(**{f"pred_{name}": v for name, v in preds.items()}).to_csv(
            OUT_DIR / f"predictions_{tag}.csv", index=False)
        summary.to_csv(OUT_DIR / f"summary_{tag}.csv")
        table.to_csv(OUT_DIR / f"folds_{tag}.csv")
        mt.plot_predictions(y_done, preds, OUT_DIR / f"pred_vs_true_{tag}.png", title)
        mt.plot_errors(y_done, preds, OUT_DIR / f"errors_{tag}.png", title)

    if args.eval == "split":
        groups = meta[SCHEME_COLUMN[args.split_by]].astype(str).to_numpy()
        test = test_groups(groups, args)
        te = np.flatnonzero(np.isin(groups, test))
        print(f"held-out {SCHEMES[args.split_by]} groups ({len(test)}, {len(te)} squares): "
              f"{'; '.join(test) or 'none, training on every square'}", flush=True)
        t0 = time.time()
        row, preds, nets = run_fold(tok, glob, idx, ctx, pairs, y_fit, n, te, relation, args, device, train_blocks,
                                    keep=True)
        if preds is None:
            raise SystemExit(f"only {row['train clusters']} training squares left after purging")
        scores = "  ".join(f"{name}: test {row[f'{name} MAE']:.1f} / train {row[f'{name} train MAE']:.1f}"
                           for name in preds)
        print(f"train {row['train clusters']} squares ({row['purged']} purged), test {len(te)}  MAE (cm)  {scores}  "
              f"[{time.time() - t0:.0f} s]", flush=True)
        table = pd.DataFrame([{"held out": "; ".join(test) or "none", **row}]).set_index("held out")
        tag = f"split_{args.split_by}_" + (("groups-" + "_".join(t.replace(",", "-") for t in test)) if args.test_groups
                                            else f"{args.test_frac:g}_seed{args.seed}" if test else "trainall") + "_" + base
        info = {"args": dict(vars(args)), "freqs": [float(f) for f in freqs], "sim_dir": sim.SIM_DIR.name,
                "exciter": str(exciter), "data_version": args.data_version, "split_by": args.split_by,
                "test_groups": test, "train_clusters": int(row["train clusters"]), "square_tiles": k}
        OUT_DIR.mkdir(parents=True, exist_ok=True)      # again here: the folder may have been removed during training
        for key, (model, norm) in nets.items():
            mt.save_net(OUT_DIR / f"model_{key}_{tag}.pt", key, model, norm, **info)
            print(f"saved {mt.MODEL_NAMES[key]} to {(OUT_DIR / f'model_{key}_{tag}.pt').relative_to(ROOT)}")
        table.to_csv(OUT_DIR / f"folds_{tag}.csv")
        if not len(te):
            print(f"no test set: wrote {OUT_DIR.relative_to(ROOT)}/folds_{tag}.csv")
            return
        pooled = {}
        for name, (p_te, _) in preds.items():
            pooled.setdefault(name, np.full(n, np.nan))[te] = p_te
        summary, done, y_done, preds = summarize(y, pooled, table)
        print(f"\nheld-out {SCHEMES[args.split_by]} groups:")
        print(summary.round(2).to_string())
        sizes = f"train {row['train clusters']} squares, test {len(te)} squares ({len(test)} {SCHEMES[args.split_by]} groups)"
        write_outputs(tag, f"{title0}, held-out {SCHEMES[args.split_by]} groups\n{sizes}", summary, done, y_done, preds,
                      table)
        print(f"\nwrote {OUT_DIR.relative_to(ROOT)}/{{predictions,summary,folds,pred_vs_true,errors}}_{tag}.*")
        return

    comparison = []
    for scheme in args.loo_keys:
        print(f"\n=== leave one {SCHEMES[scheme]} out ===", flush=True)
        groups = meta[SCHEME_COLUMN[scheme]].to_numpy()
        pooled, table = leave_one_group_out(tok, glob, idx, ctx, pairs, y_fit, groups, relation, args, device,
                                            train_blocks)
        if table.empty:
            print("no fold had training squares left")
            continue
        summary, done, y_done, preds = summarize(y, pooled, table)
        print(f"\nleave one {SCHEMES[scheme]} out, all held-out predictions pooled:")
        print(summary.round(2).to_string())
        comparison += [{"scheme": scheme, "model": name, **r} for name, r in summary.iterrows()]

        tag = f"loo_{scheme}_{base}" + ("" if args.max_folds is None else f"_folds{args.max_folds}")
        n_train, n_test = table["train clusters"], table["test clusters"]
        sizes = f"train {per_fold(n_train)} squares per fold, test {per_fold(n_test)} squares per fold, " \
                f"{len(table)} folds, {n_test.sum()} held-out predictions"
        print(f"data sizes: {sizes}")
        write_outputs(tag, f"{title0}, leave one {SCHEMES[scheme]} out\n{sizes}", summary, done, y_done, preds, table)

    if comparison:
        comparison = pd.DataFrame(comparison)
        cmp_tag = base + ("" if args.max_folds is None else f"_folds{args.max_folds}")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(OUT_DIR / f"loo_comparison_{cmp_tag}.csv", index=False)
        print("\nMAE (cm) by leave-one-out scheme:")
        print(comparison.pivot(index="scheme", columns="model", values="MAE (cm)")
              .reindex([s for s in args.loo_keys if s in set(comparison.scheme)]).round(1).to_string())
        print(f"\nwrote {OUT_DIR.relative_to(ROOT)}/{{predictions,summary,folds,pred_vs_true,errors}}_loo_<scheme>_"
              f"{cmp_tag}.* and loo_comparison_{cmp_tag}.csv")


if __name__ == "__main__":
    main()
