"""Simulated room sweeps: roomsweeps_processing/roomsweeps_wall_distance_multitag.py on the simulated data of this folder
(roomsweeps_sim_common.SIM_DIR, from T2TSionnaSim/datagen_realistic/roomsweepTagDatagen.py, ExpRoom).

Predicts the distance from the centroid of a cluster of n tags to the closest wall from every link inside the cluster.
The clusters, features, models (SVR, DeepSets MLP, frequency-fusion ResCNN, hierarchical transformer), leave one
experiment out with label-pair purge, and plots are imported unchanged from the real script. Only the data layer is
replaced, as in roomsweeps_sim_wall_distance_alllinks.py:

- experiments: every simulated experiment with a CSV, i.e. the 17 real layouts and the extended sweep (--source).
- tag positions: grid (col, row) from run_config.pkl. Real labels 1–136 keep their numbers, extended grid points get
  ids from 1000 up, so the purge drops training clusters containing a held-out grid-point pair.
- coordinates: ExpRoom metres, tile 45.72 cm. --max-span-cm and span_cm use the nominal 46 cm × grid distance, as in the
  real script. Centroid and relative tag locations (--rel-pos) use the nominal grid points. With position jitter in the
  data the traced tags are off those points, and the target, like the alllinks labels, stays nominal.
- walls: ExpRoom's four wall faces with the real names (Edge02 = x_max, Edge01 = x_min, Row-1 = y_min, Row-8 = y_max).
- θ̂, α̂: the real-format CSVs through the real bidirectional(). --exciter k uses exciter k as the only run; --exciter
  runs uses the exciters as runs (median over them, as over the real runs).
- --data-version original | improvedv2 picks the sim CSVs (see roomsweeps_sim_common.py).
- purge (--purge-by): the jitter is drawn per experiment, so the same two grid points are a different physical link in
  every experiment. By default (physical) a link is identified by the traced (jittered) positions of its two tags
  (rounded to 1 mm, from tag_positions.csv), and a training cluster is dropped only if it contains a link at exactly
  the positions of a test link. --purge-by nominal identifies links by their grid-point pair, as in the real script
  (drops every other experiment's copy of a test label pair). Either way the script checks that no link is in both
  the training and the test clusters.
- noise (--phase-noise / --attn-noise JSON, off by default; the files and functions of
  roomsweeps_sim_wall_distance_alllinks.py, now in roomsweeps_sim_common.py): phase noise is zero-mean normal with a
  per-frequency sd in degrees, attenuation noise multiplies by exp(N(0, sd/100)) with sd in percent; by default on
  every unidirectional Rx/Tx row before bidirectional() (--*-noise-level bidirectional: on θ̂ / α̂ themselves). Noise
  is drawn per link (per Rx/Tx row) before the clusters are built, so every cluster containing a link sees the same
  noisy copy of it. --noise-copies N trains on N independent noisy draws of every training cluster; the test clusters
  get their own separate draw (--noise-on train: they stay clean). Splits and the purge are made on the clean
  clusters and are the same with and without noise. The realised θ̂ / α̂ noise per frequency is printed.

Evaluation (--eval):
- loo       leave one experiment out, one fold per experiment (as in the real script).
- holdout   one training run on all links of the training experiments, tested on held-out experiments: a random
            --test-frac of them (default 0.2, by --seed) or the list --test-exps. --test-frac 0 trains on every
            experiment with no test set. Every trained network is saved to
            roomsweeps_sim_wall_distance_multitag_out/model_<net>_<tag>.pt (weights, architecture, standardization,
            settings, train / test experiments) for fine-tuning: mt.load_net(path) -> (model, norm, checkpoint).

Outputs go to roomsweeps_sim_wall_distance_multitag_out/ with the source, exciter and data version in their names.
85 experiments make 85 folds: use --source real, --max-folds or --max-clusters-per-exp for quicker runs.

    python roomsweeps_sim_wall_distance_multitag.py                              # 4 tags, every experiment, exciter 0
    python roomsweeps_sim_wall_distance_multitag.py --source real                # only the 17 real layouts
    python roomsweeps_sim_wall_distance_multitag.py --n-tags 7 --rel-pos
    python roomsweeps_sim_wall_distance_multitag.py --no-unwrap                  # raw θ̂ in [0, π), no line fit
    python roomsweeps_sim_wall_distance_multitag.py --models svr --max-clusters-per-exp 100
    python roomsweeps_sim_wall_distance_multitag.py --exciter runs --data-version improvedv2
    python roomsweeps_sim_wall_distance_multitag.py --eval holdout --models transformer      # 20% of exps held out
    python roomsweeps_sim_wall_distance_multitag.py --eval holdout --test-exps 3,7 --models transformer
    python roomsweeps_sim_wall_distance_multitag.py --eval holdout --test-frac 0 --models transformer  # train on all
    python roomsweeps_sim_wall_distance_multitag.py --eval holdout --models transformer \
        --phase-noise phase_noise_1.json --attn-noise attn_noise_1.json --noise-copies 3
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "roomsweeps_processing"))   # roomsweeps_wall_distance, roomsweeps_wall_distance_multitag
sys.path.insert(0, str(HERE))                                     # this folder's roomsweeps_sim_common

import roomsweeps_sim_common as sim                                # noqa: E402
import roomsweeps_wall_distance_multitag as mt                     # noqa: E402
from roomsweeps_wall_distance import FREQ_RANGE, GOAL_CM, metrics  # noqa: E402

# The real script's cluster builder looks these up in its own module namespace: point it at the simulated grid.
mt.label_grid = sim.label_grid
mt.grid_xy = sim.grid_xy
mt.TILE_CM = sim.TILE_CM

ROOT = sim.ROOT
OUT_DIR = HERE / "roomsweeps_sim_wall_distance_multitag_out"


def physical_pairs(link_index, idx, mm=1.0):
    """(N, K) ids of the physical links of the clusters: one id per pair of traced tag positions (rounded to mm)."""
    traced = sim.traced_positions()
    points, links = {}, {}
    point = lambda exp, tag: points.setdefault(tuple(np.round(np.asarray(traced[(exp, tag)]) * 1000 / mm).astype(int)),
                                               len(points))
    ids = np.full(max(link_index.values()) + 1, -1)
    for (exp, ta, tb), i in link_index.items():
        ids[i] = links.setdefault(tuple(sorted((point(exp, ta), point(exp, tb)))), len(links))
    return ids[idx]


def noisy_link_draws(raw, positions, exps, link_index, th, al, freqs, args):
    """Noisy (tok, glob) of every link for each noisy draw: --noise-copies training draws, plus one test draw last
    with --noise-on all. Each draw is aligned with the clean links (same link_index)."""
    seed = args.seed if args.noise_seed is None else args.noise_seed
    all_freqs = pd.concat(raw.values())["Frequency (MHz)"].unique()
    phase = attn = None
    if args.phase_noise:     # its own stream, so adding attenuation noise doesn't move the phase draws
        sd_map = sim.noise_sd_map(all_freqs, *sim.load_noise_json(args.phase_noise), args.phase_noise)
        phase = (sd_map, args.phase_noise_level, np.random.default_rng(seed))
        print(f"phase noise ({args.phase_noise}, {args.phase_noise_level}): sd per freq in band (deg) "
              + ", ".join(f"{f:g}: {sd_map[float(f)]:g}" for f in freqs))
    if args.attn_noise:
        sd_map_a = sim.noise_sd_map(all_freqs, *sim.load_noise_json(args.attn_noise), args.attn_noise)
        attn = (sd_map_a, args.attn_noise_level, np.random.default_rng([seed, 1]))
        print(f"attenuation noise ({args.attn_noise}, {args.attn_noise_level}): sd per freq in band (%) "
              + ", ".join(f"{f:g}: {sd_map_a[float(f)]:g}" for f in freqs))
    print(f"  {args.noise_copies} noisy cop{'y' if args.noise_copies == 1 else 'ies'} of the training clusters"
          + ("; test clusters noisy too (own draw)" if args.noise_on == "all" else "; test clusters clean"), flush=True)
    draws = []
    for k in range(args.noise_copies + (args.noise_on == "all")):
        bidir = {e: sim.noisy_bidir(raw[e], phase, attn) for e in exps}
        index_k, th_k, al_k, freqs_k = mt.load_links(positions, exps, bidir, (args.freq_min, args.freq_max), args.unwrap)
        assert index_k == link_index and np.array_equal(freqs_k, freqs), "noisy links don't line up with the clean ones"
        if k == 0 and phase:   # realised noise on the θ̂ medians (wrapped to ±90°, so unwrapping slips don't count)
            d = th_k - th
            print("  realised θ̂ noise sd per freq (deg): "
                  + ", ".join(f"{f:g}: {s:.1f}" for f, s in zip(freqs, np.rad2deg((d + np.pi / 2) % np.pi - np.pi / 2).std(0)))
                  + (f"; {100 * np.mean(np.round(d / np.pi) != 0):.1f}% of θ̂ values moved to another π branch by the unwrap"
                     if args.unwrap else ""))
        if k == 0 and attn and args.attn:
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.log(al_k / al)
            print("  realised α̂ noise sd per freq (%): "
                  + ", ".join(f"{f:g}: {100 * s:.1f}" for f, s in zip(freqs, np.nanstd(np.where(np.isfinite(r), r, np.nan), 0))))
        draws.append(mt.link_features(th_k, al_k, freqs, args.attn, args.unwrap))
    return draws


def test_experiments(exps, args):
    """Held-out experiments of --eval holdout: --test-exps, else a random --test-frac of exps."""
    if args.test_exps:
        test = [e.strip() for e in args.test_exps.split(",") if e.strip()]
        if unknown := set(test) - set(exps):
            raise SystemExit(f"--test-exps not among the experiments with clusters: {', '.join(sorted(unknown))}")
        return test
    n = 0 if args.test_frac <= 0 else max(1, round(args.test_frac * len(exps)))
    rng = np.random.default_rng(args.seed)
    return [exps[i] for i in sorted(rng.choice(len(exps), n, replace=False))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-tags", type=int, default=4, help="tags per cluster; all C(n, 2) links between them are used")
    ap.add_argument("--max-span-cm", type=float, default=150.0,
                    help="largest nominal distance between two tags of a cluster (negative: no limit)")
    ap.add_argument("--max-tag-wall-cm", type=float, default=None,
                    help="only use tags whose own distance to their closest wall is at most this (cm)")
    ap.add_argument("--max-clusters-per-exp", type=int, default=None, help="randomly keep at most this many per experiment")
    ap.add_argument("--models", default="svr,mlp,rescnn,transformer", help="comma-separated: svr, mlp, rescnn, transformer")
    ap.add_argument("--freq-min", type=float, default=FREQ_RANGE[0], help="MHz, inclusive")
    ap.add_argument("--freq-max", type=float, default=FREQ_RANGE[1], help="MHz, inclusive")
    ap.add_argument("--attn", action=argparse.BooleanOptionalAction, default=True,
                    help="use α̂ as features alongside θ̂ (--no-attn: phase only)")
    ap.add_argument("--unwrap", action=argparse.BooleanOptionalAction, default=True,
                    help="unwrap θ̂ along frequency and split off its straight-line fit (--no-unwrap: raw θ̂ in [0, π))")
    ap.add_argument("--rel-pos", action="store_true",
                    help="add the cluster's relative tag locations as features: lowest-label tag at (0, 0), the other "
                         "n − 1 tags' (x, y) relative to it in cm")
    ap.add_argument("--purge", action=argparse.BooleanOptionalAction, default=True,
                    help="drop training clusters containing a link of the test clusters (see --purge-by)")
    ap.add_argument("--purge-by", choices=["physical", "nominal"], default="physical",
                    help="what makes two links the same: the traced (jittered) positions of their tags, or their "
                         "grid-point (label) pair")
    ap.add_argument("--eval", choices=["loo", "holdout"], default="loo",
                    help="leave one experiment out, or one training run tested on held-out experiments")
    ap.add_argument("--test-frac", type=float, default=0.2,
                    help="holdout: fraction of the experiments held out at random (0: train on all, no test)")
    ap.add_argument("--test-exps", default=None, help="holdout: comma-separated experiments to hold out")
    ap.add_argument("--max-folds", type=int, default=None, help="loo: only hold out the first this many experiments")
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
                    help="all (default): training and test clusters both noisy, independent draws; train: test clean")
    ap.add_argument("--noise-copies", type=int, default=1,
                    help="independent noisy draws of every training cluster (augmentation; default 1)")
    ap.add_argument("--noise-seed", type=int, default=None, help="noise RNG seed (default: --seed)")
    sim.add_data_version_arg(ap)
    args = ap.parse_args()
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
    sim.set_data_version(args.data_version)
    exciter = sim.parse_exciter(args.exciter)
    if args.n_tags < 2:
        ap.error("--n-tags must be at least 2")
    args.model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    if unknown := set(args.model_keys) - set(mt.MODEL_NAMES):
        ap.error(f"unknown models: {', '.join(sorted(unknown))}")
    span = None if args.max_span_cm < 0 else args.max_span_cm
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu"))

    positions = sim.all_positions(args.source)
    exps = [e for e in positions if sim.has_experiment(e, exciter)]
    n_real = sum(positions[e]["source"].iloc[0] == "real" for e in exps)
    walls = sim.find_walls()
    print(f"simulated experiments ({sim.SIM_DIR.relative_to(ROOT)}): {len(exps)} ({n_real} real layouts, "
          f"{len(exps) - n_real} extended); exciter {exciter}; data version {args.data_version}\nloading θ̂, α̂ …",
          flush=True)
    raw = {e: sim.load_unidirectional(e, exciter) for e in exps}
    bidir = {e: sim.bidirectional(raw[e]) for e in exps}
    link_index, th, al, freqs = mt.load_links(positions, exps, bidir, (args.freq_min, args.freq_max), args.unwrap)
    tok, glob = mt.link_features(th, al, freqs, args.attn, args.unwrap)

    meta, idx, pairs, rel = mt.build_clusters(positions, exps, walls, link_index, args.n_tags, span,
                                              args.max_clusters_per_exp, args.seed, args.max_tag_wall_cm)
    if meta.empty:
        raise SystemExit("no clusters match --n-tags / --max-span-cm / --max-tag-wall-cm")
    y = meta["wall_cm"].to_numpy()
    ctx = rel if args.rel_pos else np.zeros((len(meta), 0))
    if args.purge_by == "physical":
        pairs = physical_pairs(link_index, idx)
    print(f"{len(meta)} clusters of {args.n_tags} tags ({idx.shape[1]} links each), span {meta.span_cm.min():.0f}–"
          f"{meta.span_cm.max():.0f} cm, {meta.labels.nunique()} distinct label sets; {len(freqs)} freqs "
          f"{freqs.min()}–{freqs.max()} MHz; device {device}"
          f"{f'; + {ctx.shape[1]} relative tag location features' if args.rel_pos else ''}")
    print(f"target: {y.min():.0f}–{y.max():.0f} cm, mean {y.mean():.0f}, std {y.std():.0f}; closest wall: "
          f"{meta.wall.value_counts().to_dict()}\n", flush=True)

    # clusters as blocks of len(meta) rows over blocks of len(tok) links: block 0 the test data (clean, or its own noisy
    # draw), blocks 1 … --noise-copies the noisy training copies (see mt.training_rows); no noise: block 0 only
    train_blocks = 0
    if noisy:
        draws = noisy_link_draws(raw, positions, exps, link_index, th, al, freqs, args)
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

    relation = mt.shared_tag_matrix(args.n_tags).to(device)
    nets, test = {}, []
    if args.eval == "loo":
        pooled, table = mt.leave_one_experiment_out(tok, glob, idx, ctx, pairs, y_fit, meta, relation, args, device,
                                                    train_blocks)
    else:
        test = test_experiments(list(dict.fromkeys(meta["exp"])), args)
        print(f"held-out experiments ({len(test)}): {', '.join(test) or 'none, training on every experiment'}",
              flush=True)
        pooled, table, nets = mt.held_out_experiments(tok, glob, idx, ctx, pairs, y_fit, meta, relation, args, device,
                                                      test, train_blocks)

    done = ~np.isnan(pooled["mean of train"])
    y_done, preds = y[done], {name: p[done] for name, p in pooled.items()}
    if done.any():
        summary = pd.DataFrame({name: {**metrics(y_done, p), f"≤ {GOAL_CM[1]} cm (%)": 100 * (np.abs(p - y_done) <= GOAL_CM[1]).mean(),
                                       "median |error| (cm)": np.median(np.abs(p - y_done)),
                                       "mean train MAE (cm)": table[f"{name} train MAE"].mean()}
                                for name, p in preds.items()}).T
        print("\nall held-out predictions pooled:")
        print(summary.round(2).to_string())

    OUT_DIR.mkdir(exist_ok=True)
    tag = f"n{args.n_tags}_span{'all' if span is None else f'{span:g}cm'}" + ("" if args.attn else "_phase_only") \
        + ("" if args.unwrap else "_no_unwrap") \
        + ("" if args.purge else "_no_purge") + ("_relpos" if args.rel_pos else "") \
        + ("" if args.max_tag_wall_cm is None else f"_tagwall{args.max_tag_wall_cm:g}cm") \
        + ("" if args.max_clusters_per_exp is None else f"_max{args.max_clusters_per_exp}perexp") \
        + ("" if args.purge_by == "physical" else "_purgenominal")
    if args.eval == "loo":
        tag += "" if args.max_folds is None else f"_folds{args.max_folds}"
    elif args.test_exps:
        tag += "_holdout-exps" + "-".join(test)
    else:
        tag += f"_holdout{args.test_frac:g}_seed{args.seed}" if test else "_trainall"
    tag += f"_{args.source}_exc{exciter}" + sim.version_tag()
    if args.phase_noise:
        tag += f"_pnoise-{Path(args.phase_noise).stem}" + ("-bidir" if args.phase_noise_level == "bidirectional" else "")
    if args.attn_noise:
        tag += f"_anoise-{Path(args.attn_noise).stem}" + ("-bidir" if args.attn_noise_level == "bidirectional" else "")
    if noisy:
        tag += ("-trainonly" if args.noise_on == "train" else "") \
            + (f"-x{args.noise_copies}" if args.noise_copies > 1 else "") \
            + (f"-s{args.noise_seed}" if args.noise_seed is not None else "")
    n_train, n_test = table["train clusters"], table["test clusters"]
    per_fold = lambda s: f"{s.min()}" if s.min() == s.max() else f"{s.min()}–{s.max()} (mean {s.mean():.0f})"
    sizes = f"train {per_fold(n_train)} clusters per fold, test {per_fold(n_test)} clusters per fold, " \
            f"{len(table)} folds, {n_test.sum()} held-out predictions"
    print(f"\ndata sizes: {sizes}")
    title = f"sim {sim.SIM_DIR.name} ({args.source}, exciter {exciter}): {args.n_tags} tags, {idx.shape[1]} links per " \
            f"cluster, span ≤ {'any' if span is None else f'{span:g} cm'}" \
            f"{', + relative tag locations' if args.rel_pos else ''}" \
            f"{'' if args.max_tag_wall_cm is None else f', tags ≤ {args.max_tag_wall_cm:g} cm from a wall'}" \
            f"{'' if args.unwrap else ', θ̂ wrapped'}, " \
            f"{'leave one experiment out' if args.eval == 'loo' else f'{len(test)} experiments held out'}" \
            + (" [" + ", ".join(([f"phase noise {Path(args.phase_noise).name}"] if args.phase_noise else [])
                                + ([f"attn noise {Path(args.attn_noise).name}"] if args.attn_noise else [])
                                + [f"x{args.noise_copies}", "train + test" if args.noise_on == "all" else "train only"])
               + "]" if noisy else "") + f"\n{sizes}"
    info = {"args": {k: v for k, v in vars(args).items()}, "freqs": [float(f) for f in freqs],
            "sim_dir": sim.SIM_DIR.name, "exciter": str(exciter), "data_version": args.data_version,
            "test_exps": test, "train_exps": [e for e in dict.fromkeys(meta["exp"]) if e not in test],
            "train_clusters": int(table["train clusters"].iloc[0])}
    for key, (model, norm) in nets.items():
        mt.save_net(OUT_DIR / f"model_{key}_{tag}.pt", key, model, norm, **info)
        print(f"saved {mt.MODEL_NAMES[key]} to {(OUT_DIR / f'model_{key}_{tag}.pt').relative_to(ROOT)}")
    table.to_csv(OUT_DIR / f"folds_{tag}.csv")
    if not done.any():
        print(f"no test set: wrote {OUT_DIR.relative_to(ROOT)}/folds_{tag}.csv")
        return
    meta[done].reset_index(drop=True).assign(**{f"pred_{k}": v for k, v in preds.items()}).to_csv(
        OUT_DIR / f"predictions_{tag}.csv", index=False)
    summary.to_csv(OUT_DIR / f"summary_{tag}.csv")
    mt.plot_predictions(y_done, preds, OUT_DIR / f"pred_vs_true_{tag}.png", title)
    mt.plot_errors(y_done, preds, OUT_DIR / f"errors_{tag}.png", title)
    print(f"\nwrote {OUT_DIR.relative_to(ROOT)}/{{predictions,summary,folds,pred_vs_true,errors}}_{tag}.*")


if __name__ == "__main__":
    main()
