"""Simulated counterpart of phase_calc_improvements/reprocess_improvedv2.py: re-run the sim's phase estimator with the
S11 magnitude in linear units, from the ray-traced channels already stored in the run (no ray tracing).

T2TSionnaSim/datagen_realistic/roomsweepTagDatagen.py generated ../roomsweeps_simulated_data_diffuse0.4 with --estimator hardware,
which reproduces phase_cal.cal_theta_et_al's bug on purpose: the least-squares basis [1, a_k cos(p_k), a_k sin(p_k)]
uses the VNA's |S11| in dB as a_k. The signal model itself (y = sqrt(P)·(h_exc[rx] + h_exc[tx]·(1 − G)·h_link), G the
linear S11) was always right; only the estimator is wrong. gridTagDatagen.estimate(..., estimator="linear") is the
fixed estimator (a_k = 10^(dB/20)), so v2 = the stored h_exc / h_link run through it.

For every sim_<exp>.pkl in SIM_DIR, writes next to the original CSVs, in the same real-CSV format:

    <exp>/sim_roomsweep_<exp>_exc0_improvedv2.csv
    <exp>/other_exciters/sim_roomsweep_<exp>_exc<k>_improvedv2.csv

The pickles, run_config.pkl and the original CSVs are left as they are. Before writing, each experiment is
re-estimated with the run's own estimator as well and checked against the θ̂ / V̂ / β̂ stored in its pickle, so a
mismatch between this script and the generator stops the run instead of producing a silently different dataset.
Read the outputs with --data-version improvedv2 (roomsweeps_sim_common.set_data_version, the sim scripts' flag).

Run with the T2TSionnaSim venv (it imports the generator):

    ~/T2TSionnaSim/.venv/bin/python reestimate_sim_improvedv2.py
    ~/T2TSionnaSim/.venv/bin/python reestimate_sim_improvedv2.py --sim-dir ../roomsweeps_simulated_data_diffuse0.4 --overwrite
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIM_DIR = HERE.parent / "roomsweeps_simulated_data_diffuse0.4"
GENERATOR_DIR = Path.home() / "T2TSionnaSim" / "datagen_realistic"
SUFFIX = "_improvedv2"
ESTIMATOR = "linear"


def out_csv(sim_dir, exp, k):
    """Same place and name as the generator's CSV for exciter k, with the version suffix."""
    d = Path(sim_dir) / str(exp)
    name = f"sim_roomsweep_{exp}_exc{k}{SUFFIX}.csv"
    return d / name if k == 0 else d / "other_exciters" / name


def estimate_run(gen, sim, cfg, estimator):
    return gen.estimate(sim["h_exc"], sim["h_link"], sim["pairs"], sim["tag_cal"], cfg["CAL_AMP_DB"],
                        cfg["CAL_PHASE_RAD"], cfg["EXCITER_POWER_DBM"], estimator)


def check_reproduces(gen, sim, cfg, exp):
    """Re-estimate with the run's estimator and compare with the pickle (θ̂ circularly, V̂ / β̂ relatively)."""
    theta, V, beta = estimate_run(gen, sim, cfg, cfg["ESTIMATOR"])
    d_theta = np.abs(np.angle(np.exp(1j * np.deg2rad(theta - sim["theta_deg"]))))
    d_v = np.abs(V - sim["V"]) / np.abs(sim["V"])
    d_b = np.abs(beta - sim["beta"]) / np.abs(sim["beta"])
    worst = max(np.rad2deg(np.nanmax(d_theta)), 100 * np.nanmax(d_v), 100 * np.nanmax(d_b))
    if not worst < 1e-2:   # deg / % (float32 storage)
        raise RuntimeError(f"exp {exp}: re-estimating with the run's estimator ({cfg['ESTIMATOR']!r}) doesn't reproduce "
                           f"the stored θ̂/V̂/β̂ (worst {worst:.3g} deg or %); the generator has changed since the run")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim-dir", type=Path, default=SIM_DIR, help="generator run folder (run_config.pkl, sim_*.pkl)")
    ap.add_argument("--generator-dir", type=Path, default=GENERATOR_DIR,
                    help="T2TSionnaSim/datagen_realistic (roomsweepTagDatagen.py, gridTagDatagen.py)")
    ap.add_argument("--overwrite", action="store_true", help=f"redo experiments that already have {SUFFIX} CSVs")
    args = ap.parse_args()

    sys.path.insert(0, str(args.generator_dir))
    import roomsweepTagDatagen as gen   # noqa: E402  (also provides gridTagDatagen.estimate)

    with open(args.sim_dir / "run_config.pkl", "rb") as f:
        cfg = pickle.load(f)
    if cfg["ESTIMATOR"] == ESTIMATOR:
        print(f"note: this run was already generated with --estimator {ESTIMATOR}; v2 equals the original CSVs")
    pkls = sorted(args.sim_dir.glob("sim_*.pkl"))
    print(f"{len(pkls)} experiments in {args.sim_dir}, run estimator {cfg['ESTIMATOR']!r} -> {ESTIMATOR!r}")

    t0 = time.time()
    written = skipped = 0
    shift = []
    for pkl in pkls:
        with open(pkl, "rb") as f:
            sim = pickle.load(f)
        exp, n_exc = sim["exp"], sim["h_exc"].shape[0]
        dsts = [out_csv(args.sim_dir, exp, k) for k in range(n_exc)]
        if all(d.exists() for d in dsts) and not args.overwrite:
            skipped += 1
            continue
        check_reproduces(gen, sim, cfg, exp)
        theta, V, beta = estimate_run(gen, sim, cfg, ESTIMATOR)
        # bidirectional θ̂ change (mod π), for the summary: the v1→v2 change that survives the pipeline
        bi = lambda t: np.deg2rad(t[:, :, 0] + t[:, :, 1]) / 2
        shift.append(np.rad2deg(np.angle(np.exp(2j * (bi(theta) - bi(sim["theta_deg"]))))) / 2)
        sim_v2 = {**sim, "theta_deg": theta, "V": V, "beta": beta}
        for k, dst in enumerate(dsts):
            dst.parent.mkdir(parents=True, exist_ok=True)
            gen.write_real_csv(dst, sim_v2, k)
        written += 1
    print(f"wrote {written} experiments ({n_exc if written else '-'} exciters each), skipped {skipped} "
          f"(--overwrite to redo) in {time.time() - t0:.0f}s")
    if shift:
        s = np.abs(np.concatenate([x.ravel() for x in shift]))
        s = s[np.isfinite(s)]
        print(f"bidirectional θ̂ change (mod 180°): median {np.median(s):.2f}°, 95% {np.percentile(s, 95):.2f}°, "
              f"max {s.max():.2f}°")


if __name__ == "__main__":
    main()
