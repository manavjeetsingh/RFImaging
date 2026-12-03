# Room-sweep transformer, simulated data

A copy of `roomsweeps_processing/roomsweeps_ml/` that runs on the simulated room sweeps in
`organized_multitag/roomsweeps_simulated_data/`. Those were made with `T2TSionnaSim/datagen_realistic/roomsweepTagDatagen.py`
in ExpRoom and cover the 17 real layouts plus 68 extended experiments. The model, loss, targets, splits, LOO
runner and notebooks are the same as the real-data version. Only the data layer changed. It comes from
`../roomsweeps_sim_common.py`, which `roomsweeps_sim_wall_distance_alllinks.py` uses too:

| | real version | this copy |
|---|---|---|
| experiments | `roomsweeps_data/1…17` | 85 simulated: 1–17 real layouts, 18–85 extended (`--source`) |
| floor "labels" | 1–136 | grid-point ids: real labels 1–136 kept, extended grid points ≥ 1000 |
| grid columns | 0–16 | −6…16 (negative = beyond column 0, towards the x_max wall); rows 1–14 |
| coordinates, walls | merged room scan, scan-fitted walls | ExpRoom metres and its four wall faces, same wall names |
| runs | 3 measured runs | `--exciter k`: exciter k as the only run; `--exciter runs`: the 3 exciters as runs 0–2 |
| outputs | `data/roomsweeps_K…npz`, `Saved/` | `data/roomsweeps_sim_K…_{source}_exc{k}.npz`, this folder's `Saved/` |

The simulation is noise-free (one run per exciter), and the room is 11.0 × 6.6 m, so rays reach about 11.7 m.
Use `--dist_clip` with that in mind (e.g. 1000 for most rays).

| Step | File | Output |
|---|---|---|
| 1. Generate sub-clusters | `roomsweeps_cluster_features.py` | `data/roomsweeps_sim_K{K}_P{P}[...]_{source}_exc{k}.npz` |
| 2. Train | `train_roomsweeps.py` | `Saved/ETF_rs_*.pth` + `_config.json` + `_split.csv` |
| 3. Evaluate / visualize | `roomsweeps_eval.ipynb` | tables, plots, `_perexp_eval.csv`, `_val_predictions.csv` |
| 2b. Leave-one-out training | `loo_roomsweeps.py` | `Saved/loo_<run_id>/` |
| 3b. LOO evaluation | `roomsweeps_eval_loo.ipynb` | per-fold tables and plots, `loo_perfold_eval.csv`, `loo_val_predictions.csv` |

Use the T2TSionnaSim venv: `PY=~/T2TSionnaSim/.venv/bin/python`. Run everything from this folder.

## 1. Generate

```bash
$PY roomsweeps_cluster_features.py 4 1 --max-span-cm 104                  # 19 125 sub-clusters, 6 links each (~10 s)
$PY roomsweeps_cluster_features.py 6 1 --max-span-cm 150                  # the real README's main setting
$PY roomsweeps_cluster_features.py 6 1 --max-span-cm 150 --source real    # only the 17 real layouts
$PY roomsweeps_cluster_features.py 6 1 --max-span-cm 150 --exciter runs   # 3 exciters as 3 runs (3× the samples)
```

The options are as in the real version (`K P`, `--max-span-cm`, `--max-combos-per-exp`, `--frame local|room`,
`--experiments`, `--freq-min/--freq-max`) plus `--source all|real|extended` and `--exciter 0|1|2|runs`. With 85
experiments the datasets are 5× the real ones. For example, K = 10 without a span limit is about 255 k sub-clusters
× 45 links, so use `--max-span-cm` or `--max-combos-per-exp`.

## 2. Train

```bash
D=data/roomsweeps_sim_K6_P1_span150cm_all_exc0.npz
$PY train_roomsweeps.py --dataset $D --val_columns 7 8 9 --dist_clip 1000           # location holdout
$PY train_roomsweeps.py --dataset $D --val_columns -6 -5 -4 --dist_clip 1000        # the extended columns at the x_max wall
$PY train_roomsweeps.py --dataset $D --val_experiments 8 --dist_clip 1000           # experiment holdout, link locations purged
```

The flags are the same as in the real version. `--val_columns` takes any column −6…16. Features are θ̂ and α̂, and
tag positions are opt-in (`--include_positions`).

## 3. Evaluate

`roomsweeps_eval.ipynb` uses the newest checkpoint in this folder's `Saved/` (or set `CHECKPOINT_PATH`). The room
plots draw ExpRoom and every point of the extended grid.

## Leave-one-out

```bash
$PY loo_roomsweeps.py --dataset $D --fold_by columns --gpus all --jobs_per_gpu 2 --epochs 300 --dist_clip 1000
$PY loo_roomsweeps.py --dataset $D --gpus all --jobs_per_gpu 2 --epochs 300 --dist_clip 1000      # 85 experiment folds
```

`--fold_by columns` cuts columns −6…16 into blocks of `--block_size` (default 3): −6…−4, −3…−1, 0…2, …, 15…16,
giving 8 folds. Experiment folds are one per simulated experiment in the dataset, so restrict them with
`--folds` or `--experiments` if 85 is too many. Everything else (resume with `--run_id`, `--dry_run`, forwarded
flags) works as in the real version. `roomsweeps_eval_loo.ipynb` uses the newest `Saved/loo_*` (or set `LOO_DIR`).
