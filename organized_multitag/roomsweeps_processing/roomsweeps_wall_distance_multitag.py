"""Predict the distance from the centroid of a cluster of n tags to the closest wall, from the phase and attenuation of
every link inside the cluster.

Where roomsweeps_wall_distance_alllinks.py makes one prediction per link, this script makes one per cluster: n tags of
one experiment (--n-tags, default 4) and all C(n, 2) links between them (6 links for 4 tags). The target is

    C = mean of the n tag positions (merged room scan),   target = min over the four walls of the perpendicular distance
                                                                   from C to that wall (cm)

Only compact clusters are used: the largest nominal distance between two of the tags must be at most --max-span-cm
(default 150 cm, which allows offsets up to 3 × 1 and 2 × 2 tiles). --max-clusters-per-exp randomly subsamples what is
left.

Per-link features (RF only; without --rel-pos tag positions and link lengths are never features), one median over runs
per link:

    tokens   per frequency: [θ̂ (unwrapped) minus its straight-line fit over the band, log α̂ minus its band mean]
    globals  per link:      [slope of that line, band mean of log α̂]

With --no-unwrap θ̂ stays wrapped in [0, π) and is used as it is: no straight-line fit, so the tokens are
[θ̂, log α̂ minus its band mean] and the only global is the band mean of log α̂ (none with --no-attn).

With --rel-pos every cluster also gets a context vector of relative tag locations: the cluster's tag with the lowest
floor label is put at (0, 0) and the other n − 1 tags, in increasing label order, contribute their (x, y) relative to it
(cm, merged room scan) — 2(n − 1) values, 12 for 7 tags. The SVR appends it to its pooled vector; every network
standardizes it on the training clusters and feeds it to its regression head next to the pooled link summary.

The links of a cluster have no natural order, so every model merges them in a way that does not depend on tag numbering:

- SVR          hand-made pooling to one fixed vector: mean and std across links of each token at each frequency, each
               global sorted across links, and the mean and std of each global. RBF kernel.
- MLP          DeepSets: one shared MLP embeds each link's flattened tokens and globals; the mean, max and std of the
               link embeddings feed the regression head.
- ResCNN       mid-level fusion along frequency: a shared residual CNN encodes each link and keeps the frequency axis, the
               mean and std across links are taken at every frequency, and further residual blocks process the merged map.
- Transformer  two levels: a shared transformer over frequency summarizes each link in a CLS token, then a transformer
               over the links relates them, with a learned attention bias for link pairs that share a tag or do not.

Evaluation is leave one experiment out. Clusters overlap heavily, so a random split would put the same measured link on
both sides. Every training cluster containing a label pair that the held-out experiment measured is dropped as well
(--no-purge: kept), so no test link position is seen in training.

    python roomsweeps_wall_distance_multitag.py                       # 4 tags, 6 links per cluster
    python roomsweeps_wall_distance_multitag.py --n-tags 3            # 3 tags, 3 links per cluster
    python roomsweeps_wall_distance_multitag.py --max-span-cm 131     # allow wider clusters
    python roomsweeps_wall_distance_multitag.py --models svr,rescnn   # only some of the models
    python roomsweeps_wall_distance_multitag.py --no-attn             # phase only
    python roomsweeps_wall_distance_multitag.py --no-unwrap           # raw θ̂ in [0, π), no line fit
    python roomsweeps_wall_distance_multitag.py --n-tags 7 --rel-pos  # 7 tags + their locations relative to the first

Fine-tuning a network pretrained on the simulation (--pretrained, a model_<net>_<tag>.pt written by
roomsweeps_sim_diff0.4_jitter5cm_processing/roomsweeps_sim_wall_distance_multitag.py --eval holdout; a bare file name
is looked up in that script's output folder): in every leave-one-experiment-out fold the pretrained network is
fine-tuned on that fold's (purged) training clusters and tested on the held-out experiment, next to the same network
without fine-tuning and the --models trained from scratch (--models none: only the pretrained ones). The checkpoint fixes
the features: --n-tags, --attn, --unwrap, --rel-pos and the band come from it (giving a different value is an error),
and the real frequencies must equal the simulated ones. --ft-epochs / --ft-lr set the fine-tuning (OneCycle, AdamW);
the checkpoint's simulated standardization is kept unless --ft-renorm (standardize on the fold's real training
clusters); --ft-freeze-encoder trains only the merge across links and the head. Several checkpoints of the same
features can be compared in one run.

    python roomsweeps_wall_distance_multitag.py --pretrained model_transformer_n5_span150cm_holdout0.2_seed0_all_exc0.pt \
        --models transformer
    python roomsweeps_wall_distance_multitag.py --pretrained a.pt b.pt --models none --ft-epochs 20 --ft-freeze-encoder
"""
import argparse
import hashlib
import itertools
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from roomsweeps_wall_distance import (BASELINE_COLOR, DATA_DIR, FREQ_RANGE, GOAL_CM, PART_COLORS, ROOT, TILE_CM,
                                      all_positions, find_walls, grid_xy, label_grid, link_runs, load_bidir,
                                      median_phase, metrics, wall_distance_cm)
from roomsweeps_wall_distance import (add_data_version_arg, has_experiment,  # noqa: E402
                                      set_data_version, version_tag)

OUT_DIR = Path(__file__).resolve().parent / "roomsweeps_wall_distance_multitag_out"
SIM_MODEL_DIR = ROOT / "roomsweeps_sim_diff0.4_jitter5cm_processing" / "roomsweeps_sim_wall_distance_multitag_out"
MODEL_NAMES = {"svr": "SVR", "mlp": "MLP (DeepSets)", "rescnn": "ResCNN (frequency fusion)",
               "transformer": "Transformer (hierarchical)"}


# ---------------------------------------------------------------- links and clusters

def load_links(positions, exps, bidir, freq_range, unwrap=True):
    """Median θ̂ (unwrapped, or with unwrap=False in [0, π)) and α̂ of every tag pair of every experiment:
    ({(exp, T1, T2): link index}, θ̂ (L, F), α̂ (L, F), freqs). Tag pairs without a complete run are left out."""
    index, th, al, freqs = {}, [], [], None
    for exp in exps:
        for ta, tb in itertools.combinations(sorted(positions[exp].index), 2):
            link = pd.Series({"exp": exp, "T1": ta, "T2": tb})
            theta, alpha = link_runs(bidir, link, freq_range)
            if theta.empty:
                continue
            freqs = theta.columns.to_numpy()
            index[(exp, ta, tb)] = len(th)
            th.append(median_phase(theta.to_numpy(), unwrap))
            al.append(np.median(alpha.to_numpy(), axis=0))
    return index, np.array(th), np.array(al), freqs


def link_features(th, al, freqs, attn=True, unwrap=True):
    """Per-link model inputs from θ̂, α̂ (L, F): tokens (L, F, channels) and globals (L, channels), see the module docstring.
    unwrap=False: θ̂ is wrapped, so it is used as it is, without the straight-line fit and its slope."""
    if unwrap:
        x = (freqs - freqs.mean()) / 100
        A = np.stack([x, np.ones_like(x)], 1)
        coef = th @ np.linalg.pinv(A).T             # (L, 2): slope, level
        tok, glob = [th - coef @ A.T], [coef[:, 0]]
    else:
        tok, glob = [th], []
    if attn:
        log_al = np.log(np.clip(al, 1e-6, None))
        mean_log = log_al.mean(1, keepdims=True)
        tok.append(log_al - mean_log)
        glob.append(mean_log[:, 0])
    return np.stack(tok, -1), np.stack(glob, -1) if glob else np.zeros((len(th), 0))


def build_clusters(positions, exps, walls, link_index, n_tags, max_span_cm, max_per_exp, seed, max_tag_wall_cm=None):
    """Every compact n-tag cluster with all its links measured: (meta frame, link indices (N, K), label-pair ids (N, K),
    relative tag locations (N, 2(n − 1))). The K = C(n, 2) links of a cluster are in the order of
    itertools.combinations over its sorted tags. Relative locations: the lowest-label tag at (0, 0), the others' (x, y)
    in cm relative to it, in increasing label order, flattened as x1, y1, x2, y2, ….
    With max_tag_wall_cm, only tags whose own distance to their closest wall is at most that are used."""
    rng = np.random.default_rng(seed)
    meta, idx, pairs, rels, pair_id = [], [], [], [], {}
    for exp in exps:
        pos = positions[exp]
        rows = []
        usable = sorted(pos.index)
        if max_tag_wall_cm is not None:
            usable = [t for t in usable if min(wall_distance_cm(grid_xy(*label_grid(pos.loc[t, "label"])), w)
                                               for w in walls.values()) <= max_tag_wall_cm + 1e-6]
        for tags in itertools.combinations(usable, n_tags):
            labels = [int(pos.loc[t, "label"]) for t in tags]
            grid = np.array([label_grid(l) for l in labels], float)
            span = max(TILE_CM * np.linalg.norm(grid[i] - grid[j]) for i, j in itertools.combinations(range(n_tags), 2))
            if max_span_cm is not None and span > max_span_cm + 1e-6:
                continue
            links = [link_index.get((exp, tags[i], tags[j])) for i, j in itertools.combinations(range(n_tags), 2)]
            if any(l is None for l in links):
                continue
            xy = np.array([grid_xy(*label_grid(l)) for l in sorted(labels)])
            rel = (100 * (xy[1:] - xy[0])).ravel()
            centroid = xy.mean(0)
            dists = {name: wall_distance_cm(centroid, w) for name, w in walls.items()}
            wall = min(dists, key=dists.get)
            ids = [pair_id.setdefault(tuple(sorted((labels[i], labels[j]))), len(pair_id))
                   for i, j in itertools.combinations(range(n_tags), 2)]
            rows.append(({"exp": exp, "tags": "-".join(map(str, tags)), "labels": "-".join(map(str, labels)),
                          "span_cm": span, "centroid_x": centroid[0], "centroid_y": centroid[1],
                          "wall": wall.split(" (", 1)[0], "wall_cm": dists[wall]}, links, ids, rel))
        if max_per_exp is not None and len(rows) > max_per_exp:
            rows = [rows[i] for i in sorted(rng.choice(len(rows), max_per_exp, replace=False))]
        for m, links, ids, rel in rows:
            meta.append(m)
            idx.append(links)
            pairs.append(ids)
            rels.append(rel)
    return pd.DataFrame(meta), np.array(idx), np.array(pairs), np.array(rels).reshape(len(meta), 2 * (n_tags - 1))


def shared_tag_matrix(n_tags):
    """(K, K) relation between the links of a cluster: 0 the same link, 1 they share a tag, 2 they share none."""
    links = list(itertools.combinations(range(n_tags), 2))
    return torch.tensor([[0 if a == b else 1 if set(a) & set(b) else 2 for b in links] for a in links])


# ---------------------------------------------------------------- SVR: hand-made pooling

def pooled_features(tok, glob, idx):
    """One fixed vector per cluster that does not depend on the link order."""
    t, g = tok[idx], glob[idx]                      # (N, K, F, C), (N, K, G)
    N = len(idx)
    return np.concatenate([t.mean(1).reshape(N, -1), t.std(1).reshape(N, -1), np.sort(g, axis=1).reshape(N, -1),
                           g.mean(1), g.std(1)], axis=1)


def fit_svr(tok, glob, idx, ctx, y, tr, te):
    X = np.concatenate([pooled_features(tok, glob, idx), ctx], axis=1)
    model = TransformedTargetRegressor(make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, epsilon=0.05, gamma="scale")),
                                       transformer=StandardScaler()).fit(X[tr], y[tr])
    return model.predict(X[te]), model.predict(X[tr])


# ---------------------------------------------------------------- neural networks: inputs (B, K, F, C), (B, K, G), (B, n_ctx)
# ctx is the per-cluster context vector (relative tag locations with --rel-pos, else n_ctx = 0); it joins the head input.

def set_std(x, dim):
    return x.std(dim, unbiased=False)


class DeepSetMLP(nn.Module):
    """Shared link MLP, then mean, max and std over the links."""

    def __init__(self, n_freqs, n_channels, n_global, n_ctx=0, width=128, dropout=0.1, **_):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(n_freqs * n_channels + n_global, 256), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(256, width), nn.GELU())
        self.rho = nn.Sequential(nn.Linear(3 * width + n_ctx, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, tok, glob, ctx):
        z = self.phi(torch.cat([tok.flatten(2), glob], -1))
        return self.rho(torch.cat([z.mean(1), z.amax(1), set_std(z, 1), ctx], -1)).squeeze(-1)


def res_block(width, dilation, dropout):
    return nn.Sequential(nn.BatchNorm1d(width), nn.GELU(), nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation),
                         nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout), nn.Conv1d(width, width, 3, padding=1))


class FusionResCNN(nn.Module):
    """Shared residual CNN per link, merge across links at every frequency (mean and std), residual CNN on the merged map."""

    def __init__(self, n_freqs, n_channels, n_global, n_ctx=0, width=64, dropout=0.1, **_):
        super().__init__()
        self.inp = nn.Conv1d(n_channels, width, 3, padding=1)
        self.link_blocks = nn.ModuleList(res_block(width, d, dropout) for d in (1, 2))
        self.merge = nn.Conv1d(2 * width, width, 1)
        self.fused_blocks = nn.ModuleList(res_block(width, d, dropout) for d in (4, 1))
        self.head = nn.Sequential(nn.Linear(2 * width + 4 * n_global + n_ctx, 128), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(128, 1))

    def forward(self, tok, glob, ctx):
        B, K, F, C = tok.shape
        x = self.inp(tok.reshape(B * K, F, C).transpose(1, 2))
        for block in self.link_blocks:
            x = x + block(x)
        x = x.reshape(B, K, -1, F)
        x = self.merge(torch.cat([x.mean(1), set_std(x, 1)], 1))
        for block in self.fused_blocks:
            x = x + block(x)
        g = torch.cat([glob.mean(1), set_std(glob, 1), glob.amin(1), glob.amax(1)], -1)
        return self.head(torch.cat([x.mean(-1), x.amax(-1), g, ctx], -1)).squeeze(-1)


class HierarchicalTransformer(nn.Module):
    """Transformer over frequency per link (shared), then over the links with a learned attention bias per link relation.
    The links carry no position embedding, so the output does not depend on their order."""

    def __init__(self, n_freqs, n_channels, n_global, relation, n_ctx=0, dim=64, heads=4, freq_layers=2, link_layers=2,
                 dropout=0.1):
        super().__init__()
        self.tok = nn.Linear(n_channels, dim)
        self.glob = nn.Linear(n_global, dim)
        self.pos = nn.Parameter(torch.randn(1, n_freqs, dim) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = lambda: nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, "gelu", batch_first=True, norm_first=True)
        self.freq_encoder = nn.TransformerEncoder(layer(), freq_layers, enable_nested_tensor=False)
        self.link_layers = nn.ModuleList(layer() for _ in range(link_layers))
        self.bias = nn.Parameter(torch.zeros(link_layers, 3))
        self.register_buffer("relation", relation)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(2 * dim + n_ctx, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 1))

    def forward(self, tok, glob, ctx):
        B, K, F, C = tok.shape
        cls = self.cls.expand(B * K, -1, -1) + self.glob(glob.reshape(B * K, glob.shape[-1]))[:, None]   # G may be 0
        z = self.freq_encoder(torch.cat([cls, self.tok(tok.reshape(B * K, F, C)) + self.pos], 1))[:, 0].reshape(B, K, -1)
        for bias, layer in zip(self.bias, self.link_layers):
            z = layer(z, src_mask=bias[self.relation])
        z = self.norm(z)
        return self.head(torch.cat([z.mean(1), z.amax(1), ctx], -1)).squeeze(-1)


NETS = {"mlp": DeepSetMLP, "rescnn": FusionResCNN, "transformer": HierarchicalTransformer}

# PyTorch's fused inference fast path for TransformerEncoderLayer (eval + no_grad) returns NaN on CUDA when given the
# learned float attention bias above (seen with torch 2.11+cu130; fine on CPU / MPS and in training). Use the regular path.
torch.backends.mha.set_fastpath_enabled(False)


def fit_norm(tok, glob, idx, ctx, y, tr):
    """Standardization of the inputs and target, from the training clusters tr only."""
    used = np.unique(idx[tr])
    return {"tok_mu": tok[used].mean((0, 1)), "tok_sd": tok[used].std((0, 1)) + 1e-6,
            "glob_mu": glob[used].mean(0), "glob_sd": glob[used].std(0) + 1e-6,
            "ctx_mu": ctx[tr].mean(0), "ctx_sd": ctx[tr].std(0) + 1e-6,
            "y_mu": np.float64(y[tr].mean()), "y_sd": np.float64(y[tr].std())}


def net_inputs(tok, glob, idx, ctx, norm, device):
    """Standardized (tokens, globals, link indices, context) tensors on device."""
    T = lambda a, kind=torch.float32: torch.as_tensor(np.asarray(a), dtype=kind, device=device)
    return (T((tok - norm["tok_mu"]) / norm["tok_sd"]), T((glob - norm["glob_mu"]) / norm["glob_sd"]),
            T(idx, torch.long), T((ctx - norm["ctx_mu"]) / norm["ctx_sd"]))


@torch.no_grad()
def predict_net(model, inputs, rows, norm, batch=256):
    """Predictions (cm) of model on the clusters rows; inputs from net_inputs."""
    tok_t, glob_t, idx_t, ctx_t = inputs
    if not len(rows):
        return np.empty(0)
    model.eval()
    rows = torch.as_tensor(np.asarray(rows, dtype=np.int64)).to(idx_t.device)
    out = [model(tok_t[idx_t[b]], glob_t[idx_t[b]], ctx_t[b]).cpu() for b in rows.split(batch)]
    return torch.cat(out).numpy() * norm["y_sd"] + norm["y_mu"]


def new_net(key, n_freqs, n_channels, n_global, n_ctx, n_tags, device):
    """A fresh network; model.arch keeps its constructor arguments for save_net."""
    extra = {"relation": shared_tag_matrix(n_tags)} if key == "transformer" else {}
    with warnings.catch_warnings():
        # --no-unwrap --no-attn leaves no per-link globals: the transformer's nn.Linear(0, dim) for them then only
        # adds its bias, and PyTorch warns that initializing its empty weight is a no-op
        warnings.filterwarnings("ignore", "Initializing zero-element tensors is a no-op")
        model = NETS[key](n_freqs, n_channels, n_global, n_ctx=n_ctx, **extra).to(device)
    model.arch = {"n_freqs": n_freqs, "n_channels": n_channels, "n_global": n_global, "n_ctx": n_ctx, "n_tags": n_tags}
    return model


def save_net(path, key, model, norm, **info):
    """Write a trained network for later use / fine-tuning: weights, architecture, standardization and info (plain
    Python values: feature settings, training experiments, …). Read it back with load_net."""
    torch.save({"key": key, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "arch": model.arch, "norm": {k: torch.as_tensor(np.asarray(v, dtype=np.float64)) for k, v in norm.items()},
                "info": info}, path)


def load_net(path, device="cpu"):
    """(model, norm, checkpoint) from a save_net file; norm holds numpy arrays as fit_norm returns them."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = new_net(ck["key"], **ck["arch"], device=device)
    model.load_state_dict(ck["state_dict"])
    norm = {k: v.numpy() for k, v in ck["norm"].items()}
    return model, norm, ck


ENCODERS = {"transformer": ("tok", "glob", "pos", "cls", "freq_encoder"), "mlp": ("phi",), "rescnn": ("inp", "link_blocks")}


def freeze_encoder(model, key):
    """Freeze the shared per-link encoder of a network (ENCODERS), so only the merge across links and the head train;
    returns the frozen modules (kept in eval mode while training, so their batch-norm statistics stay)."""
    modules = []
    for name in ENCODERS[key]:
        part = getattr(model, name)
        for p in ([part] if isinstance(part, nn.Parameter) else part.parameters()):
            p.requires_grad_(False)
        if isinstance(part, nn.Module):
            modules.append(part)
    return modules


def fit_net(key, tok, glob, idx, ctx, y, tr, te, relation, args, device, keep=False, init=None):
    """Train one network on the clusters tr; returns its predictions on te and tr (and, with keep, also
    (model, norm) for save_net). Inputs and target are standardized on the training clusters only.
    init: path of a save_net checkpoint (key must match it) to fine-tune instead of training a fresh network, for
    args.ft_epochs at peak lr args.ft_lr; it keeps the checkpoint's standardization unless args.ft_renorm, and with
    args.ft_freeze_encoder only the network's merge across links and head train."""
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    frozen = []
    if init is None:
        norm = fit_norm(tok, glob, idx, ctx, y, tr)
        n_tags = round((1 + math.sqrt(1 + 8 * idx.shape[1])) / 2)
        model = new_net(key, tok.shape[1], tok.shape[2], glob.shape[1], ctx.shape[1], n_tags, device)
        epochs, lr = {"mlp": (args.mlp_epochs, args.mlp_lr), "rescnn": (args.rescnn_epochs, args.rescnn_lr),
                      "transformer": (args.tf_epochs, args.tf_lr)}[key]
    else:
        model, norm, ck = load_net(init, device)
        assert ck["key"] == key, f"{init} holds a {ck['key']}, not a {key}"
        if args.ft_renorm:
            norm = fit_norm(tok, glob, idx, ctx, y, tr)
        if args.ft_freeze_encoder:
            frozen = freeze_encoder(model, key)
        epochs, lr = args.ft_epochs, args.ft_lr
    inputs = net_inputs(tok, glob, idx, ctx, norm, device)
    tok_t, glob_t, idx_t, ctx_t = inputs
    target = torch.as_tensor((y - norm["y_mu"]) / norm["y_sd"], dtype=torch.float32, device=device)

    steps = -(-len(tr) // args.batch_size)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(epochs * steps, 1), pct_start=0.05)
    tr_t = torch.as_tensor(tr)
    for _ in range(epochs):
        model.train()
        for m in frozen:
            m.eval()
        for b in tr_t[torch.randperm(len(tr), generator=gen)].split(args.batch_size):
            b = b.to(device)
            if len(b) < 2:                          # batch norm needs more than one sample
                continue
            loss = nn.functional.huber_loss(model(tok_t[idx_t[b]], glob_t[idx_t[b]], ctx_t[b]), target[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

    p_te, p_tr = predict_net(model, inputs, te, norm), predict_net(model, inputs, tr, norm)
    return (p_te, p_tr, (model, norm)) if keep else (p_te, p_tr)


# ---------------------------------------------------------------- leave one experiment out / held-out experiments

def purged(tr, te, pairs):
    """tr without the clusters that contain a link (pair id) of a cluster in te; checks that none is left in both."""
    tr = tr[~np.isin(pairs[tr], np.unique(pairs[te])).any(1)]
    assert not np.intersect1d(pairs[tr], pairs[te]).size, "a link is in both the training and the test clusters"
    return tr


def training_rows(tr, n, train_blocks):
    """Rows the models train on for the training clusters tr (rows of the first n clusters). With train_blocks = k > 0
    the cluster arrays (idx, ctx, y) hold k + 1 blocks of n rows: block 0 is the test data, blocks 1 … k are copies of
    the clusters built on noisy draws of the links, and training uses only those copies of tr."""
    if not train_blocks:
        return tr
    rows = np.concatenate([tr + b * n for b in range(1, train_blocks + 1)])
    assert rows.min(initial=n) >= n, "a training row is in the test block"
    return rows


def leave_one_experiment_out(tok, glob, idx, ctx, pairs, y, meta, relation, args, device, train_blocks=0):
    """({model: pooled held-out predictions} including "mean of train", per-fold table). meta and pairs describe the n
    clusters; idx, ctx, y may hold train_blocks noisy copies of them after the first n rows (see training_rows).
    args.pretrained (optional): [{"name", "path", "key"}] of save_net checkpoints; each fold fine-tunes every one of
    them on its training clusters (fit_net init) and also reports it as it is, without fine-tuning."""
    n = len(meta)
    exp_of = meta["exp"].to_numpy()
    pretrained = []
    for pt in getattr(args, "pretrained", None) or []:
        model, norm, _ = load_net(pt["path"], device)
        pretrained.append({**pt, "zero_shot": predict_net(model, net_inputs(tok, glob, idx, ctx, norm, device),
                                                          np.arange(len(idx)), norm)})
    folds = list(dict.fromkeys(exp_of))[:args.max_folds]
    pooled, table = {}, []
    for exp in folds:
        t0 = time.time()
        te, tr = np.flatnonzero(exp_of == exp), np.flatnonzero(exp_of != exp)
        n_before = len(tr)
        if args.purge:
            tr = purged(tr, te, pairs)
        row = {"exp": exp, "test clusters": len(te), "train clusters": len(tr), "purged": n_before - len(tr)}
        trf = training_rows(tr, n, train_blocks)
        preds = {"mean of train": (np.full(len(te), y[trf].mean()), np.full(len(trf), y[trf].mean()))}
        for key in args.model_keys:
            preds[MODEL_NAMES[key]] = fit_svr(tok, glob, idx, ctx, y, trf, te) if key == "svr" else \
                fit_net(key, tok, glob, idx, ctx, y, trf, te, relation, args, device)
        for pt in pretrained:
            preds[pt["name"] + ", no fine-tuning"] = pt["zero_shot"][te], pt["zero_shot"][trf]
            preds[pt["name"] + ", fine-tuned"] = fit_net(pt["key"], tok, glob, idx, ctx, y, trf, te, relation, args,
                                                         device, init=pt["path"])
        for name, (p_te, p_tr) in preds.items():
            pooled.setdefault(name, np.full(n, np.nan))[te] = p_te
            row[f"{name} MAE"] = mean_absolute_error(y[te], p_te)
            row[f"{name} train MAE"] = mean_absolute_error(y[trf], p_tr)
        table.append(row)
        scores = "  ".join(f"{name}: {row[f'{name} MAE']:.1f}" for name in preds)
        print(f"exp {exp:>2}  train {len(tr):4d} ({row['purged']} purged)  test {len(te):3d}  MAE (cm)  {scores}  "
              f"[{time.time() - t0:.0f} s]", flush=True)
    return pooled, pd.DataFrame(table).set_index("exp")


def held_out_experiments(tok, glob, idx, ctx, pairs, y, meta, relation, args, device, test_exps, train_blocks=0):
    """One training run on every cluster outside test_exps (purged like a fold), tested on the clusters of test_exps
    (may be none: train on everything). ({model: held-out predictions} including "mean of train" (NaN outside the
    test set), one-row table as leave_one_experiment_out's, {network key: (model, norm)} for save_net).
    train_blocks: as in leave_one_experiment_out."""
    t0 = time.time()
    n = len(meta)
    in_test = meta["exp"].isin(test_exps).to_numpy()
    te, tr = np.flatnonzero(in_test), np.flatnonzero(~in_test)
    n_before = len(tr)
    if args.purge and len(te):
        tr = purged(tr, te, pairs)
    if not len(tr):
        raise SystemExit("no training clusters left")
    row = {"exp": "held out: " + ",".join(map(str, test_exps)) if len(test_exps) else "none held out",
           "test clusters": len(te), "train clusters": len(tr), "purged": n_before - len(tr)}
    trf = training_rows(tr, n, train_blocks)
    preds = {"mean of train": (np.full(len(te), y[trf].mean()), np.full(len(trf), y[trf].mean()))}
    nets = {}
    for key in args.model_keys:
        t1 = time.time()
        if key == "svr":
            preds[MODEL_NAMES[key]] = fit_svr(tok, glob, idx, ctx, y, trf, te)
        else:
            p_te, p_tr, nets[key] = fit_net(key, tok, glob, idx, ctx, y, trf, te, relation, args, device, keep=True)
            preds[MODEL_NAMES[key]] = p_te, p_tr
        test_mae = f"test MAE {mean_absolute_error(y[te], preds[MODEL_NAMES[key]][0]):.1f} cm, " if len(te) else ""
        print(f"{MODEL_NAMES[key]}: {test_mae}train MAE {mean_absolute_error(y[trf], preds[MODEL_NAMES[key]][1]):.1f} cm"
              f"  [{time.time() - t1:.0f} s]", flush=True)
    pooled = {}
    for name, (p_te, p_tr) in preds.items():
        pooled.setdefault(name, np.full(n, np.nan))[te] = p_te
        row[f"{name} MAE"] = mean_absolute_error(y[te], p_te) if len(te) else np.nan
        row[f"{name} train MAE"] = mean_absolute_error(y[trf], p_tr)
    print(f"train {len(tr)} clusters ({row['purged']} purged), test {len(te)}  [{time.time() - t0:.0f} s]", flush=True)
    return pooled, pd.DataFrame([row]).set_index("exp"), nets


# ---------------------------------------------------------------- plots

def series_colors(names):
    colors = {"mean of train": BASELINE_COLOR}
    colors.update(zip([n for n in names if n != "mean of train"], PART_COLORS))
    return colors


def style(ax):
    ax.grid(color="#e0e0e0", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_predictions(y, preds, path, title):
    """Predicted against true distance, one panel per model."""
    names = [n for n in preds if n != "mean of train"]
    colors = series_colors(preds)
    ncols = min(len(names), 2)
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 5.2 * nrows), squeeze=False)
    hi = 1.05 * max(y.max(), *(preds[n].max() for n in names))
    for ax, name in zip(axes.flat, names):
        ax.plot([0, hi], [0, hi], color="#9a9a9a", lw=1, ls="--", zorder=1)
        ax.scatter(y, preds[name], s=14, color=colors[name], alpha=0.35, linewidths=0, zorder=2)
        ax.set_title(f"{name}  (MAE {mean_absolute_error(y, preds[name]):.1f} cm)", fontsize=11)
        ax.set_xlabel("true distance from centroid to closest wall (cm)")
        ax.set_ylabel("predicted (cm)")
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        style(ax)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_errors(y, preds, path, title, bin_cm=25):
    """Cumulative absolute error, and the MAE per bin of the true distance, against predicting the training mean."""
    colors = series_colors(preds)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    ax = axes[0]
    ax.axvspan(*GOAL_CM, color="#1baf7a", alpha=0.12, lw=0, zorder=0)
    for name, p in preds.items():
        a = np.sort(np.abs(p - y))
        ax.step(np.r_[0, a], np.r_[0, np.arange(1, len(a) + 1) / len(a)], where="post", color=colors[name], lw=2,
                ls="--" if name == "mean of train" else "-",
                label=f"{name}: {100 * (a <= GOAL_CM[1]).mean():.0f}% ≤ {GOAL_CM[1]} cm, median {np.median(a):.0f} cm")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(left=0)
    ax.set_xlabel(f"absolute error (cm), shaded: goal {GOAL_CM[0]}–{GOAL_CM[1]} cm")
    ax.set_ylabel("fraction of held-out clusters with at most this error")
    ax.set_title("Cumulative absolute error (left / higher is better)", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    ax = axes[1]
    edges = np.arange(np.floor(y.min() / bin_cm) * bin_cm, y.max() + bin_cm, bin_cm)
    b = np.digitize(y, edges) - 1
    used = [k for k in range(len(edges) - 1) if (b == k).sum() >= 5]
    x = np.arange(len(used))
    for name, p in preds.items():
        ax.plot(x, [np.abs(p - y)[b == k].mean() for k in used], color=colors[name], lw=2, marker="o", ms=8, mec="white",
                mew=1.5, ls="--" if name == "mean of train" else "-", label=name)
    ax.axhspan(*GOAL_CM, color="#1baf7a", alpha=0.12, lw=0, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{edges[k]:.0f}–{edges[k + 1]:.0f}\n({(b == k).sum()})" for k in used], fontsize=8)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("true distance from centroid to closest wall (cm), (number of held-out clusters)")
    ax.set_ylabel("MAE (cm)")
    ax.set_title("MAE by true distance", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        style(ax)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def pretrained_models(args, ap):
    """--pretrained paths -> [{"name", "path", "key", "freqs"}]; sets the feature arguments from the checkpoints."""
    given = {a.split("=")[0] for a in sys.argv[1:]}
    out, settings = [], None
    for i, raw in enumerate(args.pretrained):
        path = Path(raw)
        if not path.exists() and (SIM_MODEL_DIR / raw).exists():
            path = SIM_MODEL_DIR / raw
        if not path.exists():
            ap.error(f"--pretrained {raw}: no such file (also not in {SIM_MODEL_DIR})")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        a = ck["info"]["args"]
        s = {"n_tags": ck["arch"]["n_tags"], "attn": a["attn"], "unwrap": a.get("unwrap", True), "rel_pos": a["rel_pos"],
             "freq_min": a["freq_min"], "freq_max": a["freq_max"]}
        if settings is not None and s != settings:
            ap.error(f"--pretrained {path.name} has other features than {out[0]['path'].name}: {s} vs {settings}")
        settings = s
        name = MODEL_NAMES[ck["key"]] + " sim-pretrained" + (f" #{i + 1}" if len(args.pretrained) > 1 else "")
        out.append({"name": name, "path": path, "key": ck["key"], "freqs": ck["info"]["freqs"]})
        print(f"{name}: {path}\n  pretrained on {ck['info'].get('sim_dir', '?')} ({a.get('source', '?')}, exciter "
              f"{ck['info'].get('exciter', '?')}, data version {ck['info'].get('data_version', '?')}"
              + (f", phase noise {a['phase_noise']}" if a.get("phase_noise") else "")
              + (f", attn noise {a['attn_noise']}" if a.get("attn_noise") else "")
              + f"), {ck['info'].get('train_clusters', '?')} training clusters")
    flags = {"n_tags": ["--n-tags"], "attn": ["--attn", "--no-attn"], "unwrap": ["--unwrap", "--no-unwrap"],
             "rel_pos": ["--rel-pos"], "freq_min": ["--freq-min"], "freq_max": ["--freq-max"]}
    for k, v in settings.items():
        if getattr(args, k) != v and given & set(flags[k]):
            ap.error(f"{flags[k][0]}: the pretrained network was trained with {k} = {v}, not {getattr(args, k)}")
        setattr(args, k, v)
    print("features from the checkpoint: " + ", ".join(f"{k} = {v}" for k, v in settings.items()) + "\n")
    return out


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
    ap.add_argument("--pretrained", nargs="+", default=None, metavar="PT",
                    help="network(s) saved by the sim multitag script (--eval holdout) to fine-tune in every fold; "
                         f"bare file names are looked up in {SIM_MODEL_DIR.relative_to(ROOT)}/")
    ap.add_argument("--ft-epochs", type=int, default=60, help="fine-tuning epochs per fold")
    ap.add_argument("--ft-lr", type=float, default=2e-4, help="fine-tuning peak learning rate")
    ap.add_argument("--ft-renorm", action="store_true",
                    help="standardize on the fold's real training clusters instead of keeping the simulated "
                         "standardization of the checkpoint")
    ap.add_argument("--ft-freeze-encoder", action="store_true",
                    help="freeze the per-link encoder; fine-tune only the merge across links and the head")
    add_data_version_arg(ap)
    args = ap.parse_args()
    set_data_version(args.data_version)
    if args.pretrained:
        args.pretrained = pretrained_models(args, ap)
    if args.n_tags < 2:
        ap.error("--n-tags must be at least 2")
    args.model_keys = [m.strip() for m in args.models.split(",") if m.strip() and m.strip() != "none"]
    if unknown := set(args.model_keys) - set(MODEL_NAMES):
        ap.error(f"unknown models: {', '.join(sorted(unknown))}")
    span = None if args.max_span_cm < 0 else args.max_span_cm
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu"))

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

    meta, idx, pairs, rel = build_clusters(positions, exps, walls, link_index, args.n_tags, span, args.max_clusters_per_exp, args.seed,
                                           args.max_tag_wall_cm)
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

    relation = shared_tag_matrix(args.n_tags).to(device)
    pooled, table = leave_one_experiment_out(tok, glob, idx, ctx, pairs, y, meta, relation, args, device)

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
        + ("" if args.unwrap else "_no_unwrap") \
        + ("" if args.purge else "_no_purge") + ("_relpos" if args.rel_pos else "") \
        + ("" if args.max_tag_wall_cm is None else f"_tagwall{args.max_tag_wall_cm:g}cm")
    tag += version_tag()
    if args.pretrained:
        stems = [pt["path"].stem.removeprefix("model_") for pt in args.pretrained]
        tag += "_ft-" + ("+".join(stems) if len(stems) == 1 else
                         f"{len(stems)}models-{hashlib.md5('+'.join(stems).encode()).hexdigest()[:6]}") \
            + f"-ep{args.ft_epochs}-lr{args.ft_lr:g}" + ("-renorm" if args.ft_renorm else "") \
            + ("-frozenenc" if args.ft_freeze_encoder else "") + ("" if args.model_keys else "-only")
    n_train, n_test = table["train clusters"], table["test clusters"]
    per_fold = lambda s: f"{s.min()}" if s.min() == s.max() else f"{s.min()}–{s.max()} (mean {s.mean():.0f})"
    sizes = f"train {per_fold(n_train)} clusters per fold, test {per_fold(n_test)} clusters per fold, " \
            f"{len(table)} folds, {n_test.sum()} held-out predictions"
    print(f"\ndata sizes: {sizes}")
    title = f"{args.n_tags} tags, {idx.shape[1]} links per cluster, span ≤ " \
            f"{'any' if span is None else f'{span:g} cm'}{', + relative tag locations' if args.rel_pos else ''}" \
            f"{'' if args.max_tag_wall_cm is None else f', tags ≤ {args.max_tag_wall_cm:g} cm from a wall'}" \
            f"{'' if args.unwrap else ', θ̂ wrapped'}, leave one experiment out" \
            + (f", fine-tuning {len(args.pretrained)} sim-pretrained network(s) for {args.ft_epochs} epochs"
               if args.pretrained else "") + f"\n{sizes}"
    meta[done].reset_index(drop=True).assign(**{f"pred_{k}": v for k, v in preds.items()}).to_csv(
        OUT_DIR / f"predictions_{tag}.csv", index=False)
    summary.to_csv(OUT_DIR / f"summary_{tag}.csv")
    table.to_csv(OUT_DIR / f"folds_{tag}.csv")
    plot_predictions(y_done, preds, OUT_DIR / f"pred_vs_true_{tag}.png", title)
    plot_errors(y_done, preds, OUT_DIR / f"errors_{tag}.png", title)
    print(f"\nwrote {OUT_DIR.relative_to(ROOT)}/{{predictions,summary,folds,pred_vs_true,errors}}_{tag}.*")


if __name__ == "__main__":
    main()
