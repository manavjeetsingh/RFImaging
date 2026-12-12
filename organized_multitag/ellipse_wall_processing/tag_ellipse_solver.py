"""Tag-to-tag reflection ellipse from envelope-detector signals (tag_ellipse.pdf), with small functions per step.

Works from the RF signals, not from the stored phase / V / β estimates:
  1. envelope at the listening tag for each of the six states of the backscattering tag,
     y_m = |A h_rx + γ_m A h_tx h12|  (Eq. 6–9)                                         -> envelope
  2. six-state linear least squares y_m = u + Re(γ_m) X - Im(γ_m) Y, ẑ = (X̂ + jŶ)/û  (Eq. 13–15)  -> six_state_matrix, solve_six_states
  3. both directions, G = ẑ1 ẑ2 = h12²: exciter and exciter multipath cancel (Eq. 16–17)  -> bidirectional_G
  4. G_n = c0 e^{-j2π(2L)f/c} + c1 e^{-j2π(L+L')f/c} + c2 e^{-j2π(2L')f/c}   (Eq. 19)   -> steering_matrix
  5. for a trial (L, L'): ĉ by least squares, J = ||G - Φĉ||² (Eq. 20–21)              -> fit_amplitudes, residual
  6. (L̂12, L̂'12) = argmin_{0 < L < L'} J (Eq. 22): coarse grid, then local refinement  -> grid_search, refine, estimate_lengths
  7. optional: refine with the constraint c1² = 4 c0 c2, i.e. G = (p e^{-j2πLf/c} + q e^{-j2πL'f/c})²   -> refine_constrained
  8. ellipse: semi-major L'/2, semi-minor ½√(L'² - L²) = √(d1 d2), eccentricity L/L' (Eq. 23)   -> ellipse_params
  §13 (default, model="clutter"): a third, lumped path for the rest of the room; G has six exponentials (Eq. 30),
     grid with free coefficients (Eq. 31–32) -> structured fit of 3 lengths + 3 amplitudes (Eq. 33); L12 = shortest
     path, L'12 = the stronger of the other two, the lumped path is dropped   -> estimate_lengths_clutter, label_paths

Known backscatter states: the simulator (T2TSionnaSim gridTagDatagen.estimate) re-radiates (1 - Γ_m) of the incident
signal, Γ_m the tag's VNA-calibrated linear S11 of state m at each frequency, so γ_m = 1 - Γ_m (backscatter_states).
"""
import glob
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize

C_LIGHT = 299_792_458.0


# ---------------------------------------------------------------- inputs: channels and tag states of a simulated run

def backscatter_states(cal_amp_db, cal_phase_rad):
    """γ_m = 1 - Γ_m from the calibrated S11 (dB, rad) of one tag: (6 states, F) -> (6, F) complex."""
    return 1.0 - 10 ** (np.asarray(cal_amp_db) / 20) * np.exp(1j * np.asarray(cal_phase_rad))


def exciter_amplitude(power_dbm):
    """|A| of the exciter tone, √(P [W]); its phase is irrelevant (it cancels in G)."""
    return np.sqrt(10 ** (power_dbm / 10) * 1e-3)


def load_run_signals(run_dir):
    """Channels and tag states of every link of a simulated run (sim_*.pkl + run_config.pkl).
    Returns dict: links (DataFrame), freqs [Hz] (F,), A, h1 / h2 (links, exciters, F) exciter → Tag1 / Tag2,
    h12 (links, F) tag ↔ tag (reciprocal), gamma1 / gamma2 (links, 6, F) states of Tag1 / Tag2."""
    run_dir = Path(run_dir)
    cfg = pickle.load(open(run_dir / "run_config.pkl", "rb"))
    out = {k: [] for k in ("links", "h1", "h2", "h12", "gamma1", "gamma2")}
    for f in sorted(glob.glob(str(run_dir / "sim_*.pkl"))):
        s = pickle.load(open(f, "rb"))
        t1, t2 = s["pairs"][:, 0], s["pairs"][:, 1]
        out["links"].append(s["links"])
        out["h1"].append(s["h_exc"][:, t1].transpose(1, 0, 2))
        out["h2"].append(s["h_exc"][:, t2].transpose(1, 0, 2))
        out["h12"].append(s["h_link"][:, 0])
        out["gamma1"].append(backscatter_states(cfg["CAL_AMP_DB"][s["tag_cal"][t1]], cfg["CAL_PHASE_RAD"][s["tag_cal"][t1]]))
        out["gamma2"].append(backscatter_states(cfg["CAL_AMP_DB"][s["tag_cal"][t2]], cfg["CAL_PHASE_RAD"][s["tag_cal"][t2]]))
        freqs = np.asarray(s["freqs_hz"], float)
    sig = {k: np.concatenate(v) for k, v in out.items() if k != "links"}
    sig["links"] = pd.concat(out["links"], ignore_index=True)
    order = np.argsort(sig["links"].link.to_numpy(), kind="stable")
    sig = {k: (v.iloc[order].reset_index(drop=True) if k == "links" else v[order]) for k, v in sig.items()}
    sig.update(freqs=freqs, A=exciter_amplitude(cfg["EXCITER_POWER_DBM"]))
    return sig


# ---------------------------------------------------------------- steps 1-3: envelopes -> ẑ per direction -> G = h12²

def envelope(A, h_rx, h_tx, h12, gamma):
    """Envelope-detector outputs at the listening tag, y_m = |A h_rx + γ_m A h_tx h12| (Eq. 8–9).
    h_rx, h_tx: (..., F); h12: (..., F) broadcastable; gamma: (..., 6, F) -> (..., 6, F)."""
    B = A * h_rx[..., None, :]
    C = A * (h_tx * h12)[..., None, :]
    return np.abs(B + gamma * C)


def add_envelope_noise(y, rel_sd, rng):
    """Optional: y + N(0, rel_sd · mean_m y) per sample (detector noise relative to the carrier level |B|)."""
    return y + rng.normal(0.0, 1.0, y.shape) * rel_sd * y.mean(axis=-2, keepdims=True)


def six_state_matrix(gamma):
    """M of Eq. 14, rows [1, Re γ_m, -Im γ_m]: gamma (..., 6, F) -> (..., F, 6, 3)."""
    g = np.moveaxis(gamma, -1, -2)
    return np.stack([np.ones_like(g.real), g.real, -g.imag], axis=-1)


def solve_six_states(y, gamma):
    """Least squares [û, X̂, Ŷ] = (MᵀM)⁻¹Mᵀy and ẑ = (X̂ + jŶ)/û (Eq. 15).
    y: (..., 6, F) envelopes; gamma: (..., 6, F) states of the backscattering tag -> ẑ (..., F)."""
    M_pinv = np.linalg.pinv(six_state_matrix(gamma))                    # (..., F, 3, 6)
    sol = np.einsum("...fcm,...mf->...fc", M_pinv, y)                   # (..., F, 3)
    return (sol[..., 1] + 1j * sol[..., 2]) / sol[..., 0]


def bidirectional_G(z1, z2):
    """G = ẑ1 ẑ2 = h12² (Eq. 17)."""
    return np.asarray(z1) * np.asarray(z2)


def G_from_signals(sig, combine="mean", noise_rel_sd=None, seed=0):
    """G (links, F) from the envelope detectors of both tags. Tag1 backscatters → Tag2 listens gives ẑ2 = h1 h12 / h2;
    Tag2 backscatters → Tag1 listens gives ẑ1 = h2 h12 / h1. combine="mean" averages G over the exciters
    (G is exciter-free in theory), None keeps (links, exciters, F)."""
    h12 = sig["h12"][:, None, :]                                        # (links, 1, F) -> broadcast over exciters
    g1, g2 = sig["gamma1"][:, None], sig["gamma2"][:, None]             # (links, 1, 6, F)
    y2 = envelope(sig["A"], sig["h2"], sig["h1"], h12, g1)              # Tag2 listens while Tag1 cycles its states
    y1 = envelope(sig["A"], sig["h1"], sig["h2"], h12, g2)              # Tag1 listens while Tag2 cycles its states
    if noise_rel_sd:
        rng = np.random.default_rng(seed)
        y1, y2 = add_envelope_noise(y1, noise_rel_sd, rng), add_envelope_noise(y2, noise_rel_sd, rng)
    G = bidirectional_G(solve_six_states(y1, g2), solve_six_states(y2, g1))   # (links, exciters, F)
    return G.mean(axis=1) if combine == "mean" else G


def compensate_amplitude(G, freqs, power=0.0):
    """Multiply G by (f / f_mean)^power. power = 2 undoes the 1/f² free-space (Friis) drop of h12² so the
    amplitudes are closer to the constant ones Eq. 19 assumes; 0 = as in the note."""
    return G * (freqs / freqs.mean()) ** power


# ---------------------------------------------------------------- steps 4-5: model and residual for a trial (L, L')

def path_lengths(L, Lp):
    """The three 'path lengths' of Eq. 19: 2L, L + L', 2L'. L, Lp: arrays of the same shape -> (..., 3)."""
    L, Lp = np.asarray(L, float), np.asarray(Lp, float)
    return np.stack([2 * L, L + Lp, 2 * Lp], axis=-1)


def steering_matrix(freqs, L, Lp):
    """Φ(L, L') of Eq. 20: (..., N freqs, 3) with entries e^{-j2π ℓ f / c}."""
    lengths = path_lengths(L, Lp)
    return np.exp(-2j * np.pi * freqs[:, None] * lengths[..., None, :] / C_LIGHT)


def fit_amplitudes(G, Phi):
    """ĉ = (Φ^H Φ)^{-1} Φ^H G (Eq. 21) and the residual J = ||G - Φĉ||²."""
    c = np.linalg.lstsq(Phi, G, rcond=None)[0]
    return c, float(np.sum(np.abs(G - Phi @ c) ** 2))


def residual(x, G, freqs):
    """J(L, L') / ||G||² for x = (L, L')."""
    _, J = fit_amplitudes(G, steering_matrix(freqs, x[0], x[1]))
    return J / float(np.sum(np.abs(G) ** 2))


# ---------------------------------------------------------------- step 6: argmin over 0 < L < L'

def trial_grid(L_max=3.0, Lp_max=7.0, step=0.02, min_gap=0.1, L_min=0.05):
    """Trial pairs (L, L') on a grid with L_min ≤ L ≤ L_max, L + min_gap < L' ≤ Lp_max. The step must be well below
    the λ/4 ≈ 8 cm period of J along L and L'; min_gap keeps Φ's three columns from becoming nearly equal."""
    Lg = np.arange(L_min, L_max + 1e-9, step)
    Lpg = np.arange(L_min, Lp_max + 1e-9, step)
    LL, PP = np.meshgrid(Lg, Lpg, indexing="ij")
    keep = PP > LL + min_gap
    return LL[keep], PP[keep]


def grid_projector(freqs, L, Lp):
    """Q^H of every trial pair, Q an orthonormal basis of Φ(L, L'): J = ||G||² - ||Q^H G||². (K, 3, N)."""
    Q = np.linalg.qr(steering_matrix(freqs, L, Lp))[0]
    return Q.conj().transpose(0, 2, 1)


def grid_search(G, freqs, L, Lp, chunk=128):
    """Index of the best trial pair for every row of G (links, N) and its relative residual."""
    QH = grid_projector(freqs, L, Lp).reshape(-1, len(freqs))          # (K·3, N)
    best, best_J = np.empty(len(G), int), np.empty(len(G))
    for s in range(0, len(G), chunk):
        g = G[s:s + chunk].T                                           # (N, links)
        P = (QH @ g).reshape(len(L), 3, -1)
        energy = np.sum(np.abs(g) ** 2, axis=0)
        J = (energy[None] - np.sum(np.abs(P) ** 2, axis=1)) / energy[None]
        best[s:s + chunk] = J.argmin(axis=0)
        best_J[s:s + chunk] = J.min(axis=0)
    return best, best_J


def refine(G, freqs, L0, Lp0, min_gap=0.1):
    """Local Nelder–Mead refinement of (L, L') from a grid point, keeping L' > L + min_gap."""
    def cost(x):
        return residual(x, G, freqs) if x[1] > x[0] + min_gap and x[0] > 0 else 1e3
    r = minimize(cost, [L0, Lp0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-12, maxiter=400))
    return r.x[0], r.x[1], r.fun


def refine_constrained(G, freqs, L0, Lp0):
    """Optional step 3 of the note: impose c1² = 4 c0 c2 by fitting G = (p e^{-j2πLf/c} + q e^{-j2πL'f/c})² directly
    (p = a12, q = a'12), starting from the unconstrained (L0, Lp0). Returns L, L', relative residual."""
    c, _ = fit_amplitudes(G, steering_matrix(freqs, L0, Lp0))
    p0 = np.sqrt(c[0])
    q0 = c[1] / (2 * p0) if abs(p0) > 0 else np.sqrt(c[2])
    k = 2j * np.pi * freqs / C_LIGHT
    scale = np.sqrt(np.sum(np.abs(G) ** 2))

    def res(x):
        h = (x[2] + 1j * x[3]) * np.exp(-k * x[0]) + (x[4] + 1j * x[5]) * np.exp(-k * x[1])
        r = (G - h ** 2) / scale
        return np.concatenate([r.real, r.imag])

    x0 = [L0, Lp0, p0.real, p0.imag, q0.real, q0.imag]
    r = least_squares(res, x0)
    L, Lp = sorted(np.abs(r.x[:2]))             # triangle inequality: the shorter one is the direct path
    return L, Lp, float(np.sum(r.fun ** 2))


def estimate_lengths(G, freqs, grid=None, constrained=False, min_gap=0.1):
    """(L̂12, L̂'12) for every row of G (links, N freqs): grid search (Eq. 22) + local refinement, optionally
    followed by the constrained fit. Returns arrays L12, Lp12, relative residual J."""
    L, Lp = trial_grid(min_gap=min_gap) if grid is None else grid
    best, _ = grid_search(G, freqs, L, Lp)
    out = np.empty((len(G), 3))
    for i, (g, k) in enumerate(zip(G, best)):
        out[i] = refine(g, freqs, L[k], Lp[k], min_gap)
        if constrained:
            out[i] = refine_constrained(g, freqs, out[i, 0], out[i, 1])
    return out[:, 0], out[:, 1], out[:, 2]


# ---------------------------------------------------------------- §13: main reflector + lumped clutter (three paths)
#
# h12 = b0 e^{-j2πℓ0/λ} + b1 e^{-j2πℓ1/λ} + b2 e^{-j2πℓ2/λ}: ℓ0 = L12 (direct), one path for the main reflector and
# one lumped path for the rest of the room. G = h12² has six exponentials, lengths 2ℓ0, 2ℓ1, 2ℓ2, ℓ0+ℓ1, ℓ0+ℓ2,
# ℓ1+ℓ2 (Eq. 30). Grid over the lengths with the six coefficients free (Eq. 31–32), then the structured fit of the
# 3 lengths and 3 complex amplitudes (Eq. 33). The direct path is the shortest; of the other two the main reflector
# is the stronger one (larger |b|), and its length is L'12. The lumped path is a nuisance parameter and is dropped.

def path_sums3(l0, l1, l2):
    """The six 'path lengths' of Eq. 30: 2ℓ0, 2ℓ1, 2ℓ2, ℓ0+ℓ1, ℓ0+ℓ2, ℓ1+ℓ2 -> (..., 6)."""
    l0, l1, l2 = (np.asarray(x, float) for x in (l0, l1, l2))
    return np.stack([2 * l0, 2 * l1, 2 * l2, l0 + l1, l0 + l2, l1 + l2], axis=-1)


def steering_matrix3(freqs, l0, l1, l2):
    """Φ(ℓ0, ℓ1, ℓ2) of Eq. 31: (..., N freqs, 6)."""
    return np.exp(-2j * np.pi * freqs[:, None] * path_sums3(l0, l1, l2)[..., None, :] / C_LIGHT)


def trial_grid3(L_max=3.0, Lp_max=7.0, L_step=0.05, Lp_step=0.1, min_gap=0.1, L_min=0.05):
    """Trial triples ℓ0 < ℓ1 < ℓ2 (ℓ0 ≤ L_max, ℓ1, ℓ2 ≤ Lp_max, neighbouring lengths ≥ min_gap apart). With the six
    coefficients free the model is symmetric in ℓ1, ℓ2, so one order suffices. J varies on the scale c/B (≥ 1 m
    for B ≤ 220 MHz) once the coefficients absorb the carrier phase, so a 5–10 cm grid is fine before refinement."""
    l0 = np.arange(L_min, L_max + 1e-9, L_step)
    lp = np.arange(L_min, Lp_max + 1e-9, Lp_step)
    A, B, C = np.meshgrid(l0, lp, lp, indexing="ij")
    keep = (B > A + min_gap) & (C > B + min_gap)
    return A[keep], B[keep], C[keep]


def grid_search3(G, freqs, grid, n_starts=3, sep=0.3, chunk=16, top=400):
    """For every row of G (links, N): indices of up to n_starts grid triples with the lowest J (Eq. 32), each more
    than `sep` metres (max over the three lengths) from the ones picked before. Returns (links, n_starts) indices."""
    l0, l1, l2 = grid
    QH = np.linalg.qr(steering_matrix3(freqs, l0, l1, l2))[0].conj().transpose(0, 2, 1).reshape(-1, len(freqs))
    L3 = np.stack([l0, l1, l2], axis=1)
    out = np.full((len(G), n_starts), -1, int)
    for s in range(0, len(G), chunk):
        g = G[s:s + chunk].T
        P = (QH @ g).reshape(len(l0), 6, -1)
        J = np.sum(np.abs(g) ** 2, axis=0)[None] - np.sum(np.abs(P) ** 2, axis=1)      # (K, links)
        cand = np.argpartition(J, min(top, len(J) - 1), axis=0)[:top]                 # (top, links)
        for j in range(J.shape[1]):
            c = cand[np.argsort(J[cand[:, j], j]), j]
            picked = []
            for k in c:
                if all(np.abs(L3[k] - L3[q]).max() > sep for q in picked):
                    picked.append(k)
                    if len(picked) == n_starts:
                        break
            out[s + j, :len(picked)] = picked
    return out


def refine_structured(G, freqs, l_init, min_gap=0.1):
    """Eq. 33: fit G = (Σ_k b_k e^{-j2πℓ_k f/c})² with 3 lengths and 3 complex amplitudes from the grid triple l_init
    (ℓ0 < ℓ1 < ℓ2; amplitudes from its free-coefficient fit: b0 = √c00, b_k = c0k / 2b0). The lengths are kept
    ordered and at least min_gap apart (ℓ1 = ℓ0 + δ1, ℓ2 = ℓ1 + δ2, δ ≥ min_gap), as on the grid: without it the
    fit can split one path into two nearly equal lengths with large cancelling amplitudes. Analytic Jacobian.
    Returns (lengths (3,), b (3,), J/||G||²)."""
    l_init = np.sort(np.asarray(l_init, float))
    c, _ = fit_amplitudes(G, steering_matrix3(freqs, *l_init))          # c00, c11, c22, c01, c02, c12
    b0 = np.sqrt(c[0])
    if abs(b0) > 1e-12 * np.sqrt(np.sum(np.abs(G) ** 2)):
        b = np.array([b0, c[3] / (2 * b0), c[4] / (2 * b0)])
    else:
        b = np.sqrt(c[:3])
    k = 2j * np.pi * freqs / C_LIGHT
    scale = np.sqrt(np.sum(np.abs(G) ** 2))
    sb = np.sqrt(scale)
    T = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]], float)              # ℓ = T @ y, y = (ℓ0, δ1, δ2)

    def parts(x):
        ell = T @ x[:3]
        amp = (x[3::2] + 1j * x[4::2]) * sb
        E = np.exp(-k[:, None] * ell[None])                             # (N, 3)
        return ell, amp, E, E @ amp

    def res(x):
        r = (G - parts(x)[3] ** 2) / scale
        return np.concatenate([r.real, r.imag])

    def jac(x):
        _, amp, E, h = parts(x)
        dh_dl = -k[:, None] * amp[None] * E                             # (N, 3) ∂h/∂ℓ_i
        dh = np.concatenate([dh_dl @ T, np.stack([E * sb, 1j * E * sb], axis=2).reshape(len(k), 6)], axis=1)
        dr = -2 * h[:, None] * dh / scale                               # ∂r/∂x, complex (N, 9)
        return np.concatenate([dr.real, dr.imag])

    y0 = np.array([l_init[0], max(l_init[1] - l_init[0], min_gap * 1.001), max(l_init[2] - l_init[1], min_gap * 1.001)])
    x0 = np.concatenate([y0, np.column_stack([b.real, b.imag]).ravel() / sb])
    lb = np.r_[0.0, min_gap, min_gap, np.full(6, -np.inf)]
    r = least_squares(res, x0, jac=jac, bounds=(lb, np.full(9, np.inf)))
    _, amp, _, _ = parts(r.x)
    return T @ r.x[:3], amp, float(np.sum(r.fun ** 2))


def label_paths(lengths, amps):
    """Direct path = the shortest; main reflector = the stronger (larger |b|) of the other two, clutter = the rest.
    Returns (L12, L'12, L_r, |b_direct|, |b_wall|, |b_clutter|)."""
    i0 = int(np.argmin(lengths))
    i1, i2 = [i for i in range(3) if i != i0]
    if abs(amps[i2]) > abs(amps[i1]):
        i1, i2 = i2, i1
    return lengths[i0], lengths[i1], lengths[i2], abs(amps[i0]), abs(amps[i1]), abs(amps[i2])


def _refine_link(args):
    """Structured refinement of one link from each of its grid starts; the lowest residual, labelled."""
    g, freqs, starts, min_gap = args
    best = None
    for l_init in starts:
        fit = refine_structured(g, freqs, l_init, min_gap)
        if best is None or fit[2] < best[2]:
            best = fit
    return (*label_paths(best[0], best[1]), best[2])


def estimate_lengths_clutter(G, freqs, grid=None, n_starts=3, min_gap=0.3, n_jobs=None):
    """§13 for every row of G (links, N): grid (Eq. 32) + structured refinement (Eq. 33) from the n_starts best
    separated grid triples, keeping the lowest residual, then label_paths. The refinements run in n_jobs processes
    (default: every CPU). Returns a dict of arrays: L12, Lp12, Lr, b_direct, b_wall, b_clutter, residual."""
    import multiprocessing as mp
    import os
    grid = trial_grid3(min_gap=min_gap) if grid is None else grid
    starts = grid_search3(G, freqs, grid, n_starts=n_starts)
    L3 = np.stack(grid, axis=1)
    tasks = [(g, freqs, L3[st[st >= 0]], min_gap) for g, st in zip(G, starts)]
    n_jobs = os.cpu_count() if n_jobs is None else n_jobs
    if n_jobs > 1 and len(tasks) > 1:
        with mp.get_context("fork").Pool(n_jobs) as pool:
            out = pool.map(_refine_link, tasks, chunksize=max(1, len(tasks) // (4 * n_jobs)))
    else:
        out = [_refine_link(t) for t in tasks]
    out = np.array(out, float).reshape(len(G), 7)
    keys = ("L12", "Lp12", "Lr", "b_direct", "b_wall", "b_clutter", "residual")
    return {k: out[:, j] for j, k in enumerate(keys)}


# ---------------------------------------------------------------- step 8: the ellipse

def ellipse_params(L12, Lp12):
    """Semi-major a = L'/2, semi-minor b = ½√(L'² - L²) (= √(d1 d2)), eccentricity e = L / L' (Eq. 23)."""
    L12, Lp12 = np.asarray(L12, float), np.asarray(Lp12, float)
    return {"a": Lp12 / 2, "b": 0.5 * np.sqrt(np.clip(Lp12 ** 2 - L12 ** 2, 0, None)), "e": L12 / Lp12}


def ellipse_points(L12, Lp12, n=200):
    """x, y of the ellipse in the frame of the note: origin at the midpoint of t1 t2, x from t1 to t2."""
    p = ellipse_params(L12, Lp12)
    t = np.linspace(0, 2 * np.pi, n)
    return p["a"] * np.cos(t), p["b"] * np.sin(t)


def select_band(sig, freq_range_mhz=None):
    """Signals restricted to the tones with freq_range_mhz[0] ≤ f ≤ freq_range_mhz[1] (MHz); None = all tones."""
    if freq_range_mhz is None:
        return sig
    keep = (sig["freqs"] >= freq_range_mhz[0] * 1e6) & (sig["freqs"] <= freq_range_mhz[1] * 1e6)
    if not keep.any():
        raise ValueError(f"no simulated tone in {freq_range_mhz} MHz")
    out = {k: (v[..., keep] if isinstance(v, np.ndarray) and v.shape[-1:] == keep.shape else v) for k, v in sig.items()}
    out["freqs"] = sig["freqs"][keep]
    return out


def solve_ellipses(sig, freq_range_mhz=None, combine="mean", freq_power=0.0, constrained=False, min_gap=None,
                   noise_rel_sd=None, seed=0, model="clutter", n_starts=3, n_jobs=None):
    """Signals of a run (load_run_signals) -> one row per link: L12_hat, Lp12_hat, a_hat, b_hat, eccentricity_hat,
    residual (relative J at the estimate). freq_range_mhz: (f_min, f_max) band used for the fit; None = all tones.
    model="clutter" (default): §13, direct + main reflector + lumped clutter (adds Lr_hat and the path amplitudes);
    model="single": §10, direct + one reflector (constrained: optional c1² = 4c0c2 refinement)."""
    sig = select_band(sig, freq_range_mhz)
    G = compensate_amplitude(G_from_signals(sig, combine, noise_rel_sd, seed), sig["freqs"], freq_power)
    return fit_ellipses(G, sig["freqs"], model=model, constrained=constrained, min_gap=min_gap, n_starts=n_starts,
                        index={"link": sig["links"].link.to_numpy()}, n_jobs=n_jobs)


def fit_ellipses(G, freqs, model="clutter", constrained=False, min_gap=None, n_starts=3, index=None, n_jobs=None):
    """G (links, N), already band-limited and compensated -> DataFrame of the fitted lengths and the ellipse.
    Rows of G with a non-finite value get NaN. min_gap: smallest separation of the fitted path lengths [m]; default
    0.3 for "clutter", 0.1 for "single"."""
    ok = np.isfinite(G).all(axis=1)
    if min_gap is None:
        min_gap = 0.3 if model == "clutter" else 0.1
    cols = {}
    if model == "clutter":
        r = estimate_lengths_clutter(G[ok], freqs, n_starts=n_starts, min_gap=min_gap, n_jobs=n_jobs)
        for k, v in r.items():
            cols[k] = np.full(len(G), np.nan)
            cols[k][ok] = v
        L12, Lp12, J = cols.pop("L12"), cols.pop("Lp12"), cols.pop("residual")
        extra = {"Lr_hat": cols["Lr"], "amp_direct": cols["b_direct"], "amp_wall": cols["b_wall"],
                 "amp_clutter": cols["b_clutter"]}
    elif model == "single":
        L12, Lp12, J = (np.full(len(G), np.nan) for _ in range(3))
        L12[ok], Lp12[ok], J[ok] = estimate_lengths(G[ok], freqs, constrained=constrained, min_gap=min_gap)
        extra = {}
    else:
        raise ValueError(f"model must be 'clutter' or 'single', not {model!r}")
    p = ellipse_params(L12, Lp12)
    return pd.DataFrame({**(index or {}), "L12_hat": L12, "Lp12_hat": Lp12, "a_hat": p["a"], "b_hat": p["b"],
                         "eccentricity_hat": p["e"], "residual": J, **extra})


# ---------------------------------------------------------------- §7 with the direct path known (L12 from elsewhere)
# tag_ellipse.pdf §7 (Eq. 15-18) with L12 fixed, e.g. from a distance SVR. Step 1: grid over (L'12, L_r) only, six
# coefficients free (Eq. 15-16), the lowest J (Eq. 17). Step 2: from the grid result, amplitudes a12, a'12, a_r =
# square roots of the first three entries of p̂, signs chosen to match the cross terms 2a12a'12 and 2a12a_r; then
# Eq. 18 over the two remaining lengths and three complex amplitudes (8 real unknowns) by bounded least squares.
# real_amps=True: a12, a'12, a_r real (as in Eq. 15 of the note). The starts still come from the complex-coefficient
# grid (its J is smooth on the c/B scale); with real coefficients J oscillates every ≈ λ/2, so each start is moved to the
# lowest-J (ℓ1, ℓ2) of a 1 cm scan within ±20 cm (local_scan_real, six real coefficients: least squares on the stacked
# real and imaginary parts, Φ_r = [Re Φ; Im Φ], G_r = [Re G; Im G]); then Eq. 18 with 5 real unknowns (2 lengths, 3
# real amplitudes).


def _stack_real(Phi, G):
    """[Re; Im] stacking along the frequency axis: Phi (..., N, c) -> (..., 2N, c), G (N,) -> (2N,)."""
    return np.concatenate([Phi.real, Phi.imag], axis=-2), np.concatenate([G.real, G.imag])


def fit_amplitudes_real(G, Phi):
    """Real coefficients p̂ = argmin ||G − Φp||² over p ∈ ℝ^c and the residual J."""
    M, g = _stack_real(Phi, G)
    p = np.linalg.lstsq(M, g, rcond=None)[0]
    return p, float(np.sum((g - M @ p) ** 2))

def grid_search_fixed_L12(G, freqs, L12, Lp_max=7.0, step=0.05, min_gap=0.3, n_starts=3, sep=0.3):
    """Step 1 for one link: trial (L'12, L_r) with L12 + min_gap ≤ L'12, L'12 + min_gap ≤ L_r ≤ Lp_max (the model is
    symmetric in the two with free coefficients, so one order suffices). Returns up to n_starts (ℓ1, ℓ2) with the
    lowest J, each more than `sep` from those picked before."""
    lp = np.arange(L12 + min_gap, Lp_max + 1e-9, step)
    A, B = np.meshgrid(lp, lp, indexing="ij")
    keep = B >= A + min_gap - 1e-9
    A, B = A[keep], B[keep]
    Q = np.linalg.qr(steering_matrix3(freqs, np.full_like(A, L12), A, B))[0]        # (K, N, 6)
    J = np.sum(np.abs(G) ** 2) - np.sum(np.abs(np.einsum("knc,n->kc", Q.conj(), G)) ** 2, axis=1)
    picked = []
    for k in np.argsort(J):
        if all(max(abs(A[k] - A[q]), abs(B[k] - B[q])) > sep for q in picked):
            picked.append(k)
            if len(picked) == n_starts:
                break
    return np.column_stack([A[picked], B[picked]])


def note_amplitudes(p, real_amps=False):
    """Step 2 start: a = √(first three entries of p̂), the signs of a'12 and a_r chosen so that 2a12a'12 and 2a12a_r
    match the fourth and fifth entries. real_amps: p̂ real, a = √max(p̂, 0) real."""
    a = np.sqrt(np.clip(np.real(p[:3]), 0, None)) if real_amps else np.sqrt(p[:3].astype(complex))
    for i, c in ((1, p[3]), (2, p[4])):
        if abs(-2 * a[0] * a[i] - c) < abs(2 * a[0] * a[i] - c):
            a[i] = -a[i]
    return a


def local_scan_real(G, freqs, L12, l1, l2, min_gap=0.3, half=0.2, step=0.01):
    """Real amplitudes: J no longer absorbs the carrier phase, so it oscillates every ≈ λ/2 in each length and a
    start from the (smooth) complex-coefficient grid can sit on the wrong fringe; a sign flip of a weak amplitude
    looks like a λ/2 shift of its length. Scan ℓ1, ℓ2 on a `step` grid within ±half of the start (gaps ≥ min_gap) with
    six real coefficients and return the (ℓ1, ℓ2) of lowest J."""
    d = np.arange(-half, half + 1e-9, step)
    A, B = np.meshgrid(l1 + d, l2 + d, indexing="ij")
    keep = (A >= L12 + min_gap - 1e-9) & (B >= A + min_gap - 1e-9)
    A, B = A[keep], B[keep]
    if not len(A):
        return l1, l2
    M, g = _stack_real(steering_matrix3(freqs, np.full_like(A, L12), A, B), G)
    Q = np.linalg.qr(M)[0]
    J = np.sum(g ** 2) - np.sum(np.einsum("knc,n->kc", Q, g) ** 2, axis=1)
    k = int(np.argmin(J))
    return A[k], B[k]


def refine_fixed_L12(G, freqs, L12, l_init, min_gap=0.3, real_amps=False):
    """Eq. 18 with L12 fixed: G = (a12 e^{-j2πL12/λ} + a'12 e^{-j2πℓ1/λ} + a_r e^{-j2πℓ2/λ})², unknowns ℓ1, ℓ2 and
    the three complex amplitudes. ℓ1 = L12 + δ1, ℓ2 = ℓ1 + δ2 with δ ≥ min_gap keep the order and gaps of the grid
    (bounded trust-region least squares, as refine_structured; an unbounded Levenberg-Marquardt step can throw the
    lengths far off). real_amps: the three amplitudes real (5 unknowns). Returns (lengths (3,), amps (3,), J/||G||²)."""
    l1, l2 = l_init
    if real_amps:
        l1, l2 = local_scan_real(G, freqs, L12, l1, l2, min_gap)
    Phi = steering_matrix3(freqs, L12, l1, l2)
    p = fit_amplitudes_real(G, Phi)[0] if real_amps else fit_amplitudes(G, Phi)[0]
    scale = np.sqrt(np.sum(np.abs(G) ** 2))
    a0 = note_amplitudes(p, real_amps) / np.sqrt(scale)
    k = 2j * np.pi * freqs / C_LIGHT

    def lengths(x):
        return np.array([L12, L12 + x[0], L12 + x[0] + x[1]])

    def amps(x):
        return (x[2:5] if real_amps else x[2::2] + 1j * x[3::2]) * np.sqrt(scale)

    def res(x):
        r = (G - (np.exp(-k[:, None] * lengths(x)[None]) @ amps(x)) ** 2) / scale
        return np.concatenate([r.real, r.imag])

    d0 = np.maximum([l1 - L12, l2 - l1], min_gap * 1.001)
    x0 = np.concatenate([d0, a0.real if real_amps else np.column_stack([a0.real, a0.imag]).ravel()])
    n_amp = 3 if real_amps else 6
    lb = np.r_[min_gap, min_gap, np.full(n_amp, -np.inf)]
    r = least_squares(res, x0, bounds=(lb, np.full(2 + n_amp, np.inf)))
    return lengths(r.x), amps(r.x).astype(complex), float(np.sum(r.fun ** 2))


def _fit_fixed_L12_link(args):
    g, freqs, L12, min_gap, n_starts, real_amps = args
    if not (np.isfinite(L12) and np.isfinite(g).all()):
        return (np.nan,) * 7
    best = None
    for l_init in grid_search_fixed_L12(g, freqs, L12, min_gap=min_gap, n_starts=n_starts):   # complex grid: smooth J
        fit = refine_fixed_L12(g, freqs, L12, l_init, min_gap, real_amps)
        if best is None or fit[2] < best[2]:
            best = fit
    lengths, amps, J = best
    i1, i2 = (1, 2) if abs(amps[1]) >= abs(amps[2]) else (2, 1)      # L'12 = the stronger reflected path
    return lengths[0], lengths[i1], lengths[i2], abs(amps[0]), abs(amps[i1]), abs(amps[i2]), J


def fit_ellipses_fixed_L12(G, freqs, L12, min_gap=0.3, n_starts=3, n_jobs=None, real_amps=False):
    """§7 (Eq. 15-18) for every row of G (links, N; band-limited and compensated) with the direct path fixed to
    L12 (links,). L'12 = the stronger of the two reflected paths, L_r the other. DataFrame: L12_hat (= L12), Lp12_hat,
    Lr_hat, amp_direct, amp_wall, amp_clutter, residual (J/||G||²), a_hat, b_hat, eccentricity_hat.
    real_amps: a12, a'12, a_r real (Eq. 15 as written in the note); default complex."""
    import multiprocessing as mp
    import os
    tasks = [(g, freqs, float(l), min_gap, n_starts, real_amps) for g, l in zip(G, L12)]
    n_jobs = os.cpu_count() if n_jobs is None else n_jobs
    if n_jobs > 1 and len(tasks) > 1:
        with mp.get_context("fork").Pool(n_jobs) as pool:
            out = pool.map(_fit_fixed_L12_link, tasks, chunksize=max(1, len(tasks) // (4 * n_jobs)))
    else:
        out = [_fit_fixed_L12_link(t) for t in tasks]
    out = pd.DataFrame(out, columns=["L12_hat", "Lp12_hat", "Lr_hat", "amp_direct", "amp_wall", "amp_clutter",
                                     "residual"])
    p = ellipse_params(out.L12_hat, out.Lp12_hat)
    return out.assign(a_hat=p["a"], b_hat=p["b"], eccentricity_hat=p["e"])


# ---------------------------------------------------------------- §10 with the direct path known: one reflector only
# G = (p e^{-j2πL12/λ} + q e^{-j2πL'/λ})² with L12 fixed. Step 1: grid over L' alone with the three coefficients of
# Eq. 19 free (J smooth on the c/B scale). Step 2: local refinement of L' with free coefficients. Step 3 (constrained):
# the structured fit with c1² = 4c0c2, unknowns L' and the two complex amplitudes p, q (bounded L' ≥ L12 + min_gap).

def _fit_fixed_L12_single_link(args):
    g, freqs, L12, min_gap, Lp_max, step, constrained = args
    if not (np.isfinite(L12) and np.isfinite(g).all()):
        return (np.nan,) * 5
    lp = np.arange(L12 + min_gap, Lp_max + 1e-9, step)
    Q = np.linalg.qr(steering_matrix(freqs, np.full_like(lp, L12), lp))[0]          # (K, N, 3)
    J = np.sum(np.abs(g) ** 2) - np.sum(np.abs(np.einsum("knc,n->kc", Q.conj(), g)) ** 2, axis=1)
    lp0 = lp[int(np.argmin(J))]
    r = minimize(lambda x: residual([L12, x[0]], g, freqs) if x[0] >= L12 + min_gap else 1e3, [lp0],
                 method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-12, maxiter=200))
    Lp, Jr = float(r.x[0]), float(r.fun)
    c, _ = fit_amplitudes(g, steering_matrix(freqs, L12, Lp))
    p, q = np.sqrt(c[0]), (c[1] / (2 * np.sqrt(c[0])) if abs(c[0]) > 0 else np.sqrt(c[2]))
    if constrained:
        k = 2j * np.pi * freqs / C_LIGHT
        scale = np.sqrt(np.sum(np.abs(g) ** 2))

        def res(x):
            h = (x[1] + 1j * x[2]) * np.exp(-k * L12) + (x[3] + 1j * x[4]) * np.exp(-k * (L12 + x[0]))
            rr = (g - h ** 2) / scale
            return np.concatenate([rr.real, rr.imag])

        x0 = [max(Lp - L12, min_gap * 1.001), p.real, p.imag, q.real, q.imag]
        lb = np.r_[min_gap, np.full(4, -np.inf)]
        rl = least_squares(res, x0, bounds=(lb, np.full(5, np.inf)))
        Lp, Jr = L12 + rl.x[0], float(np.sum(rl.fun ** 2))
        p, q = rl.x[1] + 1j * rl.x[2], rl.x[3] + 1j * rl.x[4]
    return L12, Lp, abs(p), abs(q), Jr


def fit_ellipses_fixed_L12_single(G, freqs, L12, min_gap=0.1, Lp_max=7.0, step=0.02, constrained=True, n_jobs=None):
    """§10 single-reflector model for every row of G (links, N; band-limited and compensated) with the direct path
    fixed to L12 (links,): only L'12 and the amplitudes are fitted. constrained: final c1² = 4c0c2 structured fit.
    DataFrame: L12_hat (= L12), Lp12_hat, amp_direct, amp_wall, residual (J/||G||²), a_hat, b_hat, eccentricity_hat."""
    import multiprocessing as mp
    import os
    tasks = [(g, freqs, float(l), min_gap, Lp_max, step, constrained) for g, l in zip(G, L12)]
    n_jobs = os.cpu_count() if n_jobs is None else n_jobs
    if n_jobs > 1 and len(tasks) > 1:
        with mp.get_context("fork").Pool(n_jobs) as pool:
            out = pool.map(_fit_fixed_L12_single_link, tasks, chunksize=max(1, len(tasks) // (4 * n_jobs)))
    else:
        out = [_fit_fixed_L12_single_link(t) for t in tasks]
    out = pd.DataFrame(out, columns=["L12_hat", "Lp12_hat", "amp_direct", "amp_wall", "residual"])
    p = ellipse_params(out.L12_hat, out.Lp12_hat)
    return out.assign(a_hat=p["a"], b_hat=p["b"], eccentricity_hat=p["e"])
