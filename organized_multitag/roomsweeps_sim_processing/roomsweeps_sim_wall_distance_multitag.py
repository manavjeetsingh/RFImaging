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

Outputs go to roomsweeps_sim_wall_distance_multitag_out/ with the source, exciter and data version in their names.
85 experiments make 85 folds: use --source real, --max-folds or --max-clusters-per-exp for quicker runs.

    python roomsweeps_sim_wall_distance_multitag.py                              # 4 tags, every experiment, exciter 0
    python roomsweeps_sim_wall_distance_multitag.py --source real                # only the 17 real layouts
    python roomsweeps_sim_wall_distance_multitag.py --n-tags 7 --rel-pos
    python roomsweeps_sim_wall_distance_multitag.py --models svr --max-clusters-per-exp 100
    python roomsweeps_sim_wall_distance_multitag.py --exciter runs --data-version improvedv2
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
    ap.add_argument("--rel-pos", action="store_true",
                    help="add the cluster's relative tag locations as features: lowest-label tag at (0, 0), the other "
                         "n − 1 tags' (x, y) relative to it in cm")
    ap.add_argument("--purge", action=argparse.BooleanOptionalAction, default=True,
                    help="drop training clusters containing a label pair measured by the held-out experiment")
    ap.add_argument("--max-folds", type=int, default=None, help="only hold out the first this many experiments")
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
    sim.add_data_version_arg(ap)
    args = ap.parse_args()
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
    bidir = {e: sim.load_bidir(e, exciter) for e in exps}
    link_index, th, al, freqs = mt.load_links(positions, exps, bidir, (args.freq_min, args.freq_max))
    tok, glob = mt.link_features(th, al, freqs, args.attn)

    meta, idx, pairs, rel = mt.build_clusters(positions, exps, walls, link_index, args.n_tags, span,
                                              args.max_clusters_per_exp, args.seed, args.max_tag_wall_cm)
    if meta.empty:
        raise SystemExit("no clusters match --n-tags / --max-span-cm / --max-tag-wall-cm")
    y = meta["wall_cm"].to_numpy()
    ctx = rel if args.rel_pos else np.zeros((len(meta), 0))
    print(f"{len(meta)} clusters of {args.n_tags} tags ({idx.shape[1]} links each), span {meta.span_cm.min():.0f}–"
          f"{meta.span_cm.max():.0f} cm, {meta.labels.nunique()} distinct label sets; {len(freqs)} freqs "
          f"{freqs.min()}–{freqs.max()} MHz; device {device}"
          f"{f'; + {ctx.shape[1]} relative tag location features' if args.rel_pos else ''}")
    print(f"target: {y.min():.0f}–{y.max():.0f} cm, mean {y.mean():.0f}, std {y.std():.0f}; closest wall: "
          f"{meta.wall.value_counts().to_dict()}\n", flush=True)

    relation = mt.shared_tag_matrix(args.n_tags).to(device)
    pooled, table = mt.leave_one_experiment_out(tok, glob, idx, ctx, pairs, y, meta, relation, args, device)

    done = ~np.isnan(pooled["mean of train"])
    y_done, preds = y[done], {name: p[done] for name, p in pooled.items()}
    summary = pd.DataFrame({name: {**metrics(y_done, p), f"≤ {GOAL_CM[1]} cm (%)": 100 * (np.abs(p - y_done) <= GOAL_CM[1]).mean(),
                                   "median |error| (cm)": np.median(np.abs(p - y_done)),
                                   "mean train MAE (cm)": table[f"{name} train MAE"].mean()}
                            for name, p in preds.items()}).T
    print("\nall held-out predictions pooled:")
    print(summary.round(2).to_string())

    OUT_DIR.mkdir(exist_ok=True)
    tag = f"n{args.n_tags}_span{'all' if span is None else f'{span:g}cm'}" + ("" if args.attn else "_phase_only") \
        + ("" if args.purge else "_no_purge") + ("_relpos" if args.rel_pos else "") \
        + ("" if args.max_tag_wall_cm is None else f"_tagwall{args.max_tag_wall_cm:g}cm") \
        + ("" if args.max_clusters_per_exp is None else f"_max{args.max_clusters_per_exp}perexp") \
        + ("" if args.max_folds is None else f"_folds{args.max_folds}")
    tag += f"_{args.source}_exc{exciter}" + sim.version_tag()
    n_train, n_test = table["train clusters"], table["test clusters"]
    per_fold = lambda s: f"{s.min()}" if s.min() == s.max() else f"{s.min()}–{s.max()} (mean {s.mean():.0f})"
    sizes = f"train {per_fold(n_train)} clusters per fold, test {per_fold(n_test)} clusters per fold, " \
            f"{len(table)} folds, {n_test.sum()} held-out predictions"
    print(f"\ndata sizes: {sizes}")
    title = f"sim {sim.SIM_DIR.name} ({args.source}, exciter {exciter}): {args.n_tags} tags, {idx.shape[1]} links per " \
            f"cluster, span ≤ {'any' if span is None else f'{span:g} cm'}" \
            f"{', + relative tag locations' if args.rel_pos else ''}" \
            f"{'' if args.max_tag_wall_cm is None else f', tags ≤ {args.max_tag_wall_cm:g} cm from a wall'}, " \
            f"leave one experiment out\n{sizes}"
    meta[done].reset_index(drop=True).assign(**{f"pred_{k}": v for k, v in preds.items()}).to_csv(
        OUT_DIR / f"predictions_{tag}.csv", index=False)
    summary.to_csv(OUT_DIR / f"summary_{tag}.csv")
    table.to_csv(OUT_DIR / f"folds_{tag}.csv")
    mt.plot_predictions(y_done, preds, OUT_DIR / f"pred_vs_true_{tag}.png", title)
    mt.plot_errors(y_done, preds, OUT_DIR / f"errors_{tag}.png", title)
    print(f"\nwrote {OUT_DIR.relative_to(ROOT)}/{{predictions,summary,folds,pred_vs_true,errors}}_{tag}.*")


if __name__ == "__main__":
    main()
