"""Predict the distance from the centre of a fixed square of 4 tags to the closest wall, from the phase and attenuation
of the 6 links between them.

Same as roomsweeps_wall_distance_multitag.py --n-tags 4, but every cluster has the same layout: the 4 tags on the
corners of one floor square,

    (c, r) ── (c + k, r)
      │    ╲ ╱    │           k = --square-tiles (default 1: one tile, 46 cm sides, 65 cm diagonals)
      │    ╱ ╲    │           4 sides + 2 diagonals = 6 links
    (c, r + k) ── (c + k, r + k)

instead of every compact 4-tag subset. In the leapfrog sweep (3 adjacent columns × rows 1–5 per experiment) this gives
2 × 4 = 8 unit squares per experiment. The target is

    C = mean of the 4 tag positions (merged room scan),   target = min over the four walls of the perpendicular distance
                                                                   from C to that wall (cm)

Features and models (SVR, DeepSets MLP, ResCNN, hierarchical transformer) are those of
roomsweeps_wall_distance_multitag.py and are imported from it.

Evaluation is leave one group out, for each scheme in --loo:

    experiment  all squares of one experiment
    square      all measurements of one square position (col, row) on the floor, across experiments
    column      all squares whose left column is that grid column
    row         all squares whose top row is that grid row
    wall        all squares whose closest wall is that wall

In every fold, training squares that contain a label pair measured by a held-out square are dropped (--no-purge: kept),
so no test link position is seen in training. There is no --rel-pos: the layout is fixed, so the
relative tag locations would be the same for every cluster. As there, the models never see tag positions, link
directions or link lengths, and they merge the 6 links independently of their order.

    python roomsweeps_wall_distance_square.py                         # unit squares, all models
    python roomsweeps_wall_distance_square.py --square-tiles 2        # 2 × 2 tile squares
    python roomsweeps_wall_distance_square.py --models svr,rescnn     # only some of the models
    python roomsweeps_wall_distance_square.py --no-attn               # phase only
    python roomsweeps_wall_distance_square.py --loo experiment,square # only some leave-one-out schemes
    python roomsweeps_wall_distance_square.py --no-unwrap             # raw θ̂ in [0, π), no line fit

Fine-tuning a network pretrained on the simulation (--pretrained, a model_<net>_<tag>.pt written by
roomsweeps_sim_diff0.4_jitter5cm_processing/roomsweeps_sim_wall_distance_square.py --eval split, or by
roomsweeps_sim_wall_distance_multitag.py --eval holdout --n-tags 4; a bare file name is looked up in those scripts'
output folders): in every fold of every --loo scheme the pretrained network is fine-tuned on that fold's (purged)
training squares and tested on the held-out squares, next to the same network without fine-tuning and the --models
trained from scratch (--models none: only the pretrained ones). The checkpoint fixes the features: --attn, --unwrap and
the band come from it (giving a different value is an error); it must be a 4-tag network without relative tag
locations, and the real frequencies must equal the simulated ones. --ft-epochs / --ft-lr set the fine-tuning (OneCycle,
AdamW); the checkpoint's simulated standardization is kept unless --ft-renorm (standardize on the fold's real training
squares); --ft-freeze-encoder trains only the merge across links and the head. Several checkpoints of the same features
can be compared in one run.

    python roomsweeps_wall_distance_square.py --pretrained model_transformer_split_experiment_trainall_square1x1_all_exc0.pt \\
        --models transformer --loo experiment
    python roomsweeps_wall_distance_square.py --pretrained a.pt b.pt --models none --ft-epochs 20 --ft-freeze-encoder
"""
import argparse
import hashlib
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roomsweeps_wall_distance import (FREQ_RANGE, GOAL_CM, ROOT, TILE_CM, add_data_version_arg, all_positions,
                                      find_walls, grid_xy, has_experiment, label_grid, load_bidir, metrics,
                                      set_data_version, version_tag, wall_distance_cm)
from sklearn.metrics import mean_absolute_error

from roomsweeps_wall_distance_multitag import (MODEL_NAMES, SIM_MODEL_DIR, fit_net, fit_svr, link_features, load_links,
                                               load_net, net_inputs, plot_errors, plot_predictions, predict_net,
                                               pretrained_models, shared_tag_matrix)

OUT_DIR = Path(__file__).resolve().parent / "roomsweeps_wall_distance_square_out"
SIM_SQUARE_MODEL_DIR = ROOT / "roomsweeps_sim_diff0.4_jitter5cm_processing" / "roomsweeps_sim_wall_distance_square_out"
N_TAGS = 4
LOO_SCHEMES = {"experiment": "experiment", "square": "square position", "column": "grid column", "row": "grid row",
               "wall": "closest wall"}
LOO_COLUMN = {"experiment": "exp", "square": "square", "column": "col", "row": "row", "wall": "wall"}


def build_square_clusters(positions, exps, walls, link_index, k):
    """Every k × k tile square whose 4 corners hold a tag and whose 6 links are measured: (meta frame,
    link indices (N, 6), label-pair ids (N, 6)). As in roomsweeps_wall_distance_multitag.build_clusters, the links of
    a cluster are in the order of itertools.combinations over its tags sorted by tag number."""
    meta, idx, pairs, pair_id = [], [], [], {}
    for exp in exps:
        pos = positions[exp]
        tag_at = {label_grid(pos.loc[t, "label"]): t for t in pos.index}      # (col, row) -> tag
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
            centroid = np.mean([grid_xy(*g) for g in corners], axis=0)
            dists = {name: wall_distance_cm(centroid, w) for name, w in walls.items()}
            wall = min(dists, key=dists.get)
            meta.append({"exp": exp, "tags": "-".join(map(str, tags)), "labels": "-".join(map(str, labels)),
                         "square": f"{c},{r}", "col": c, "row": r, "span_cm": TILE_CM * k * np.sqrt(2),
                         "centroid_x": centroid[0], "centroid_y": centroid[1],
                         "wall": wall.split(" (", 1)[0], "wall_cm": dists[wall]})
            idx.append(links)
            pairs.append([pair_id.setdefault(tuple(sorted((labels[i], labels[j]))), len(pair_id))
                          for i, j in itertools.combinations(range(N_TAGS), 2)])
    return pd.DataFrame(meta), np.array(idx), np.array(pairs)


def zero_shot(tok, glob, idx, ctx, args, device):
    """args.pretrained with each network's predictions on every square, without fine-tuning, as "zero_shot"."""
    out = []
    for pt in args.pretrained or []:
        model, norm, _ = load_net(pt["path"], device)
        out.append({**pt, "zero_shot": predict_net(model, net_inputs(tok, glob, idx, ctx, norm, device),
                                                   np.arange(len(idx)), norm)})
    return out


def leave_one_group_out(tok, glob, idx, ctx, pairs, y, groups, relation, args, device, pretrained=()):
    """Hold out each value of groups in turn: ({model: pooled held-out predictions} including "mean of train",
    per-fold table). pretrained (from zero_shot): every fold also reports each pretrained network as it is and
    fine-tuned on the fold's training squares."""
    folds = list(dict.fromkeys(groups))[:args.max_folds]
    pooled, table = {}, []
    for value in folds:
        t0 = time.time()
        te, tr = np.flatnonzero(groups == value), np.flatnonzero(groups != value)
        n_before = len(tr)
        if args.purge:
            tr = tr[~np.isin(pairs[tr], np.unique(pairs[te])).any(1)]
        row = {"held out": value, "test clusters": len(te), "train clusters": len(tr), "purged": n_before - len(tr)}
        if len(tr) < 2:
            print(f"{value!s:>8}  skipped: {len(tr)} training squares left after purging", flush=True)
            continue
        preds = {"mean of train": (np.full(len(te), y[tr].mean()), np.full(len(tr), y[tr].mean()))}
        for key in args.model_keys:
            preds[MODEL_NAMES[key]] = fit_svr(tok, glob, idx, ctx, y, tr, te) if key == "svr" else \
                fit_net(key, tok, glob, idx, ctx, y, tr, te, relation, args, device)
        for pt in pretrained:
            preds[pt["name"] + ", no fine-tuning"] = pt["zero_shot"][te], pt["zero_shot"][tr]
            preds[pt["name"] + ", fine-tuned"] = fit_net(pt["key"], tok, glob, idx, ctx, y, tr, te, relation, args,
                                                         device, init=pt["path"])
        for name, (p_te, p_tr) in preds.items():
            pooled.setdefault(name, np.full(len(y), np.nan))[te] = p_te
            row[f"{name} MAE"] = mean_absolute_error(y[te], p_te)
            row[f"{name} train MAE"] = mean_absolute_error(y[tr], p_tr)
        table.append(row)
        scores = "  ".join(f"{name}: {row[f'{name} MAE']:.1f}" for name in preds)
        print(f"{value!s:>8}  train {len(tr):4d} ({row['purged']} purged)  test {len(te):3d}  MAE (cm)  {scores}  "
              f"[{time.time() - t0:.0f} s]", flush=True)
    return pooled, pd.DataFrame(table).set_index("held out")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--square-tiles", type=int, default=1, help="side of the square in floor tiles")
    ap.add_argument("--models", default="svr,mlp,rescnn,transformer", help="comma-separated: svr, mlp, rescnn, transformer")
    ap.add_argument("--freq-min", type=float, default=FREQ_RANGE[0], help="MHz, inclusive")
    ap.add_argument("--freq-max", type=float, default=FREQ_RANGE[1], help="MHz, inclusive")
    ap.add_argument("--attn", action=argparse.BooleanOptionalAction, default=True,
                    help="use α̂ as features alongside θ̂ (--no-attn: phase only)")
    ap.add_argument("--unwrap", action=argparse.BooleanOptionalAction, default=True,
                    help="unwrap θ̂ along frequency and split off its straight-line fit (--no-unwrap: raw θ̂ in [0, π))")
    ap.add_argument("--loo", default=",".join(LOO_SCHEMES),
                    help="comma-separated leave-one-out schemes: " + ", ".join(LOO_SCHEMES))
    ap.add_argument("--purge", action=argparse.BooleanOptionalAction, default=True,
                    help="drop training squares containing a label pair measured by a held-out square")
    ap.add_argument("--max-folds", type=int, default=None, help="only hold out the first this many groups of each scheme")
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
    ap.add_argument("--pretrained", nargs="+", default=None, metavar="PT",
                    help="network(s) saved by the sim square script (--eval split) or the sim multitag script "
                         "(--eval holdout, 4 tags) to fine-tune in every fold; bare file names are looked up in "
                         f"{SIM_SQUARE_MODEL_DIR.relative_to(ROOT)}/ and {SIM_MODEL_DIR.relative_to(ROOT)}/")
    ap.add_argument("--ft-epochs", type=int, default=60, help="fine-tuning epochs per fold")
    ap.add_argument("--ft-lr", type=float, default=2e-4, help="fine-tuning peak learning rate")
    ap.add_argument("--ft-renorm", action="store_true",
                    help="standardize on the fold's real training squares instead of keeping the simulated "
                         "standardization of the checkpoint")
    ap.add_argument("--ft-freeze-encoder", action="store_true",
                    help="freeze the per-link encoder; fine-tune only the merge across links and the head")
    add_data_version_arg(ap)
    args = ap.parse_args()
    set_data_version(args.data_version)
    if args.square_tiles < 1:
        ap.error("--square-tiles must be at least 1")
    if args.pretrained:
        # pretrained_models looks bare names up in the sim multitag folder only: try the sim square folder first
        args.pretrained = [str(SIM_SQUARE_MODEL_DIR / p) if not Path(p).exists() and (SIM_SQUARE_MODEL_DIR / p).exists()
                           else p for p in args.pretrained]
        args.n_tags, args.rel_pos = N_TAGS, False      # fixed here; pretrained_models checks / sets them from the checkpoint
        args.pretrained = pretrained_models(args, ap)
        if args.n_tags != N_TAGS or args.rel_pos:
            ap.error(f"--pretrained must be a {N_TAGS}-tag network without relative tag locations (--rel-pos); got "
                     f"n_tags = {args.n_tags}, rel_pos = {args.rel_pos}")
        if any(pt["key"] == "svr" for pt in args.pretrained):
            ap.error("--pretrained: only networks can be fine-tuned")
    args.model_keys = [m.strip() for m in args.models.split(",") if m.strip() and m.strip() != "none"]
    if unknown := set(args.model_keys) - set(MODEL_NAMES):
        ap.error(f"unknown models: {', '.join(sorted(unknown))}")
    args.loo_keys = [m.strip() for m in args.loo.split(",") if m.strip()]
    if unknown := set(args.loo_keys) - set(LOO_SCHEMES):
        ap.error(f"unknown --loo schemes: {', '.join(sorted(unknown))}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu"))
    k = args.square_tiles

    positions = all_positions()
    exps = [e for e in positions if has_experiment(e)]
    walls = find_walls()
    print(f"experiments: {', '.join(exps)}\nloading θ̂, α̂ …", flush=True)
    bidir = {e: load_bidir(e) for e in exps}
    link_index, th, al, freqs = load_links(positions, exps, bidir, (args.freq_min, args.freq_max), args.unwrap)
    tok, glob = link_features(th, al, freqs, args.attn, args.unwrap)
    for pt in args.pretrained or []:
        if not np.array_equal(np.asarray(pt["freqs"], float), freqs.astype(float)):
            raise SystemExit(f"{pt['path'].name}: trained on {pt['freqs']} MHz, the real links have {list(freqs)}")
        sim_k = torch.load(pt["path"], map_location="cpu", weights_only=True)["info"].get("square_tiles")
        if sim_k is not None and sim_k != k:
            print(f"warning: {pt['path'].name} was trained on {sim_k} × {sim_k} tile squares, fine-tuning on {k} × {k}")

    meta, idx, pairs = build_square_clusters(positions, exps, walls, link_index, k)
    if meta.empty:
        raise SystemExit(f"no complete {k} × {k} tile squares of tags found")
    y = meta["wall_cm"].to_numpy()
    ctx = np.zeros((len(meta), 0))
    print(f"{len(meta)} squares of {k} × {k} tiles ({TILE_CM * k:.0f} cm sides, {idx.shape[1]} links each), "
          f"{meta.labels.nunique()} distinct label sets, per experiment {meta.exp.value_counts().min()}–"
          f"{meta.exp.value_counts().max()}; {len(freqs)} freqs {freqs.min()}–{freqs.max()} MHz; device {device}")
    print(f"target: {y.min():.0f}–{y.max():.0f} cm, mean {y.mean():.0f}, std {y.std():.0f}; closest wall: "
          f"{meta.wall.value_counts().to_dict()}\n", flush=True)

    relation = shared_tag_matrix(N_TAGS).to(device)
    OUT_DIR.mkdir(exist_ok=True)
    base = f"square{k}x{k}" + ("" if args.attn else "_phase_only") + ("" if args.unwrap else "_no_unwrap") \
        + ("" if args.purge else "_no_purge") + ("" if args.max_folds is None else f"_folds{args.max_folds}") \
        + version_tag()
    if args.pretrained:
        stems = [pt["path"].stem.removeprefix("model_") for pt in args.pretrained]
        base += "_ft-" + ("+".join(stems) if len(stems) == 1 else
                          f"{len(stems)}models-{hashlib.md5('+'.join(stems).encode()).hexdigest()[:6]}") \
            + f"-ep{args.ft_epochs}-lr{args.ft_lr:g}" + ("-renorm" if args.ft_renorm else "") \
            + ("-frozenenc" if args.ft_freeze_encoder else "") + ("" if args.model_keys else "-only")
    pretrained = zero_shot(tok, glob, idx, ctx, args, device)
    per_fold = lambda s: f"{s.min()}" if s.min() == s.max() else f"{s.min()}–{s.max()} (mean {s.mean():.0f})"
    comparison = []
    for scheme in args.loo_keys:
        print(f"\n=== leave one {LOO_SCHEMES[scheme]} out ===", flush=True)
        groups = meta[LOO_COLUMN[scheme]].to_numpy()
        pooled, table = leave_one_group_out(tok, glob, idx, ctx, pairs, y, groups, relation, args, device, pretrained)
        if table.empty:
            print("no fold had training squares left")
            continue

        done = ~np.isnan(pooled["mean of train"])
        y_done, preds = y[done], {name: p[done] for name, p in pooled.items()}
        summary = pd.DataFrame({name: {**metrics(y_done, p),
                                       f"≤ {GOAL_CM[1]} cm (%)": 100 * (np.abs(p - y_done) <= GOAL_CM[1]).mean(),
                                       "median |error| (cm)": np.median(np.abs(p - y_done)),
                                       "mean train MAE (cm)": table[f"{name} train MAE"].mean()}
                                for name, p in preds.items()}).T
        print(f"\nleave one {LOO_SCHEMES[scheme]} out, all held-out predictions pooled:")
        print(summary.round(2).to_string())
        comparison += [{"scheme": scheme, "model": name, **row} for name, row in summary.iterrows()]

        tag = f"loo_{scheme}_{base}"
        n_train, n_test = table["train clusters"], table["test clusters"]
        sizes = f"train {per_fold(n_train)} squares per fold, test {per_fold(n_test)} squares per fold, " \
                f"{len(table)} folds, {n_test.sum()} held-out predictions"
        print(f"data sizes: {sizes}")
        title = f"4 tags on a {k} × {k} tile square, {idx.shape[1]} links{'' if args.unwrap else ', θ̂ wrapped'}, " \
                f"leave one {LOO_SCHEMES[scheme]} out" \
                + (f", fine-tuning {len(pretrained)} sim-pretrained network(s) for {args.ft_epochs} epochs"
                   if pretrained else "") + f"\n{sizes}"
        meta[done].reset_index(drop=True).assign(**{f"pred_{n}": v for n, v in preds.items()}).to_csv(
            OUT_DIR / f"predictions_{tag}.csv", index=False)
        summary.to_csv(OUT_DIR / f"summary_{tag}.csv")
        table.to_csv(OUT_DIR / f"folds_{tag}.csv")
        plot_predictions(y_done, preds, OUT_DIR / f"pred_vs_true_{tag}.png", title)
        plot_errors(y_done, preds, OUT_DIR / f"errors_{tag}.png", title)

    if comparison:
        comparison = pd.DataFrame(comparison)
        comparison.to_csv(OUT_DIR / f"loo_comparison_{base}.csv", index=False)
        mae_col = "MAE (cm)"
        print(f"\n{mae_col} by leave-one-out scheme:")
        print(comparison.pivot(index="scheme", columns="model", values=mae_col)
              .reindex([s for s in args.loo_keys if s in set(comparison.scheme)]).round(1).to_string())
    print(f"\nwrote {OUT_DIR.relative_to(ROOT)}/{{predictions,summary,folds,pred_vs_true,errors}}_loo_<scheme>_{base}.* "
          f"and loo_comparison_{base}.csv")

if __name__ == "__main__":
    main()
