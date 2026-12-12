"""SVR that predicts the eccentricity e = L12 / L'12 of a real room-sweep link directly from its signals.

Feature groups (one row per unordered pair, G = mean over the 3 runs, hardware delay removed as in real_ellipse_data):

  ripple    the direct path removed from G: G' = G (f/f̄)² e^{+j4πf L12_svr/c} / mean|G|, with L12 from the old-data
            SVR (real_ellipse_data.svr_L12). Per frequency: log|G'| minus its mean (amplitude ripple) and the
            unwrapped ∠G' minus its least-squares line (phase ripple).
  fit       outputs of the envelope fit (tag_ellipse_solver §13): ê, L̂'12 − L̂12, L̂r − L̂12, |b_wall/b_direct|,
            |b_clutter/b_direct|, relative residual.
  quality   reliability of the measurement: run-to-run spread of G, residual of the six-state least squares,
            modulation depth of the six channel amplitudes, fraction of readings outside the PV calibration
            (improvedv4 "PV Out Of Range"), log mean |G|.
  delay     (optional) matched-filter profile of the ripple: |mean_f (G'/mean G' − 1) e^{+j2πfΔ/c}| on a grid of
            excess paths Δ.
  length    (optional) L12 from the old-data SVR and from the envelope fit.

No tag IDs, positions or link direction. Tag IDs are used only by a baseline that shows how much a model can get by
recognising the tags (each floor label always holds the same tag in these sweeps).
"""
import numpy as np
import pandas as pd

import real_ellipse_data as red
import tag_ellipse_solver as tes

C = 299792458.0
DELAY_GRID_M = np.arange(0.2, 4.01, 0.1)


# ---------------------------------------------------------------- per-pair measurement quality

def pair_quality(env, cfg, tag_mac, delay_ns=red.DELAY_NS, agg=red.AGG):
    """One row per (exp, a < b): run-to-run spread of G, six-state LS residual, modulation depth, PV-out fraction,
    log mean |G| (same chain as real_ellipse_data.pair_G)."""
    # env["pv_out"]: the improvedv4 CSV's PV Out Of Range flag (judged on the p70 values), see red.read_processed_csv
    env = env.assign(_y=list(red.amplitudes(env, cfg, tag_mac, agg)))
    freqs = np.sort(env.freq_mhz.unique()).astype(float) * 1e6
    F = len(freqs)
    states = {t: red.tag_states(cfg, tag_mac[t], freqs, delay_ns) for t in tag_mac}
    rows = []
    for exp, e in env.groupby("exp", sort=False):
        runs = np.sort(e.run.unique())
        e = e.sort_values(["rx", "tx", "run", "freq_mhz"])
        Y, P = {}, {}
        for (rx, tx), g in e.groupby(["rx", "tx"]):
            Y[(rx, tx)] = np.moveaxis(np.stack(g._y.to_numpy()).reshape(len(runs), F, 6), -1, -2)  # (runs, 6, F)
            P[(rx, tx)] = g.pv_out.mean()
        tags = sorted({k[0] for k in Y})
        for i, a in enumerate(tags):
            for b in tags[i + 1:]:
                ya, yb = Y[(a, b)], Y[(b, a)]
                za, zb = tes.solve_six_states(ya, states[b][None]), tes.solve_six_states(yb, states[a][None])
                G = za * zb                                                               # (runs, F), delay in the states
                Gm = np.nanmean(G, axis=0)
                res = []
                for y, gam in ((ya, states[b]), (yb, states[a])):
                    M = tes.six_state_matrix(gam)                                         # (F, 6, 3)
                    sol = np.einsum("fcm,rmf->rfc", np.linalg.pinv(M), y)
                    fit = np.einsum("fmc,rfc->rmf", M, sol)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        r = np.linalg.norm(y - fit, axis=1) / np.linalg.norm(y - y.mean(axis=1, keepdims=True), axis=1)
                    res.append(np.where(np.isfinite(r), r, np.nan))
                depth = np.concatenate([(y.max(axis=1) - y.min(axis=1)) / y.mean(axis=1) for y in (ya, yb)])
                rows.append({"exp": exp, "a": a, "b": b,
                             "q_run_spread": np.nanmean(np.nanstd(G, axis=0) / np.abs(Gm).mean()),
                             "q_ls_resid": np.nanmedian(np.concatenate(res)),
                             "q_mod_depth": np.log10(np.nanmean(depth)),
                             "q_pv_out": 0.5 * (P[(a, b)] + P[(b, a)]),
                             "q_log_absG": np.log10(np.abs(Gm).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- feature groups

def derotate(G, freqs, L12):
    """G (f/f̄)² e^{+j4πf L12/c} / mean|G|: the direct path's phase slope and the overall level removed."""
    Gc = tes.compensate_amplitude(G, freqs, 2) * np.exp(4j * np.pi * freqs[None] * np.asarray(L12)[:, None] / C)
    return Gc / np.abs(Gc).mean(axis=1, keepdims=True)


def ripple_features(Gd, freqs):
    amp = np.log(np.abs(Gd))
    amp -= amp.mean(axis=1, keepdims=True)
    ph = np.unwrap(np.angle(Gd), axis=1)
    f = (freqs - freqs.mean()) / 1e6
    D = np.column_stack([np.ones_like(f), f])
    ph -= (ph @ np.linalg.pinv(D).T) @ D.T
    return np.concatenate([amp, ph], axis=1)


def delay_features(Gd, freqs, grid=DELAY_GRID_M):
    r = Gd / Gd.mean(axis=1, keepdims=True) - 1
    return np.abs(r @ np.exp(2j * np.pi * freqs[:, None] * grid[None] / C)) / len(freqs)


def fit_features(fit):
    bd = np.abs(fit.amp_direct.to_numpy())
    return np.column_stack([fit.eccentricity_hat, fit.Lp12_hat - fit.L12_hat, fit.Lr_hat - fit.L12_hat,
                            np.abs(fit.amp_wall.to_numpy()) / bd, np.abs(fit.amp_clutter.to_numpy()) / bd,
                            fit.residual])


def feature_groups(df, G, freqs):
    """df: one row per pair (aligned with G) holding the fit columns, L12_svr and the q_* columns."""
    Gd = derotate(G, freqs, df.L12_svr.to_numpy())
    return {"ripple": ripple_features(Gd, freqs), "fit": fit_features(df),
            "quality": df[[c for c in df if c.startswith("q_")]].to_numpy(float),
            "delay": delay_features(Gd, freqs), "length": df[["L12_svr", "L12_hat"]].to_numpy(float)}


def tag_onehot(df, tags):
    X = np.zeros((len(df), len(tags)))
    idx = {t: i for i, t in enumerate(tags)}
    for r, (a, b) in enumerate(zip(df.a, df.b)):
        X[r, idx[a]] = X[r, idx[b]] = 1
    return X


# ---------------------------------------------------------------- model and evaluation

def make_svr(C_=1.0, epsilon=0.01):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=C_, epsilon=epsilon))


def predict_split(X, y, train, test, model=make_svr):
    X = np.nan_to_num(X)
    return np.clip(model().fit(X[train], y[train]).predict(X[test]), 0, 1)


def loeo(X, y, groups, model=make_svr):
    """Leave one experiment out: the same tags at the same floor labels appear in training (fingerprint leak)."""
    pred = np.full(len(y), np.nan)
    for g in np.unique(groups):
        te = groups == g
        pred[te] = predict_split(X, y, ~te, te, model)
    return pred


def shifted(X, y, groups, test_groups=("16", "17"), model=make_svr):
    """Train on the other experiments, test on the shifted-row layouts (exps 16, 17: rows 3–7, other wall)."""
    te = np.isin(groups, test_groups)
    pred = np.full(len(y), np.nan)
    pred[te] = predict_split(X, y, ~te, te, model)
    return pred
