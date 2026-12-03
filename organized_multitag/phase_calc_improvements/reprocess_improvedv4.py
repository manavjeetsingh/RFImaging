"""Rewrite every experiment CSV under a data folder with the improved v4 processing: v3 (v1's robust MPP extraction and
70th-percentile channel aggregation, linear S11 magnitude, then the real -> simulated phase delay / attenuation ratio
transformation, see reprocess_improvedv3.py), with the S11 calibration read from all_s11_linear.csv and a 2.5 ns
hardware delay (v3: 2.65 ns).

The S11 source. v2/v3 read all_s11_poly.csv, whose "Amplituds" column holds |S11| in dB for the 2025+ VNA folders, and
convert it with a_k = 10^(dB/20) (reprocess_improvedv2.linearize_s11). v4 reads the "Amp_lin" column of
all_s11_linear.csv (written by calibrations/vna_data_prc_linear.py, which detects the VNA's unit per raw sweep and
stores both Amp_dB and Amp_lin), so no unit is assumed here. Frequencies and Phases are used as before: phase in deg ->
rad, unwrapped and interpolated at the row's frequency by phase_calc_original.cal_theta_et_al.

The delay. v4 removes DELAY_NS = 2.5 ns from every unidirectional phase (Phase - 360 * f * tau, as in v3). The value is
measured on the multitag ranging data against ground-truth distances: the unwrapped link phase gives d + c * 2.5 ns
(~ +0.75 m) at every link length with the linear S11, and removing 2.5 ns brings the unwrap error from ~76 cm to ~14 cm
(median). v3's 2.65 ns was fitted against the simulation (real - sim slope) instead. collection.py applies the same
2.5 ns at collection time (its HW_DELAY_NS), so the live "Unidirectional Phase (deg)" of new data already has it removed;
v4 recomputes from the traces and does not depend on that column. The beta / --alpha-ratio scaling is v3's, unchanged.

v4 always recomputes the phases from 'Voltages (mV)' (there is no --from-v2: the S11 is the thing that changes).
For each sub-directory of DATA_DIR holding an experiment CSV <name>.csv, writes <name>_improvedv4.csv next to it with
the same columns as v3:
    Unidirectional Phase (deg), Unidirectional V, Unidirectional beta   transformed (delay removed, beta / ratio)
    Unidirectional Phase v2 (deg), Unidirectional beta v2               untransformed (the linear-S11 fit itself)
    PV Out Of Range                                                      see reprocess_improvedv3.py
Read the outputs with --data-version improvedv4.

    python reprocess_improvedv4.py ../roomsweeps_data
    python reprocess_improvedv4.py ../roomsweeps_data --overwrite --jobs 16
    python reprocess_improvedv4.py ../roomsweeps_data --s11-linear /path/to/all_s11_linear.csv
"""
import argparse
import ast
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import phase_calc_original as pco
import reprocess_improvedv2 as v2
import reprocess_improvedv3 as v3
from reprocess_improvedv1 import channels_from_header

SUFFIX = "_improvedv4"
DELAY_NS = 2.5           # hardware delay removed from every unidirectional phase (ns); v3.DELAY_NS is 2.65
S11_LINEAR_PATH = v2.CALIB_DIR / "VNA_data_Sept2026/processed/all_s11_linear.csv"
LINEAR_MAX = 1.05        # a passive load has |S11| <= 1 (same margin as vna_data_prc_linear.py)


def build_s11_cfg_linear(s11_linear):
    """cfg['s11'][mac][channel] = {'freq' (Hz), 'phase' (rad), 'amp' (linear |S11|)} from all_s11_linear.csv."""
    df = pd.read_csv(s11_linear)
    missing = {"Tag MAC", "Channel", "Frequencies", "Phases", "Amp_lin"} - set(df.columns)
    if missing:
        raise ValueError(f"{s11_linear}: missing columns {sorted(missing)} (not a vna_data_prc_linear.py output?)")
    out = {}
    for _, r in df.iterrows():
        freq = np.asarray(ast.literal_eval(r["Frequencies"]), float)
        phase = np.deg2rad(np.asarray(ast.literal_eval(r["Phases"]), float))
        amp = np.asarray(ast.literal_eval(r["Amp_lin"]), float)
        if not (len(freq) == len(phase) == len(amp)) or len(freq) < 2:
            raise ValueError(f"{s11_linear}: {r['Tag MAC']} channel {r['Channel']}: lengths "
                             f"{len(freq)}/{len(phase)}/{len(amp)}")
        if not (np.all(amp > 0) and amp.max() <= LINEAR_MAX):
            raise ValueError(f"{s11_linear}: {r['Tag MAC']} channel {r['Channel']}: Amp_lin "
                             f"{amp.min():.3g} ... {amp.max():.3g} is not a linear |S11| in (0, {LINEAR_MAX}]")
        out.setdefault(r["Tag MAC"].replace("_", ":"), {})[int(r["Channel"])] = {"freq": freq, "phase": phase,
                                                                                 "amp": amp}
    return out


def load_hw_config_v4(s11_linear=S11_LINEAR_PATH, pv_data=v2.PV_DATA_PATH):
    return {"s11": build_s11_cfg_linear(s11_linear), "pv": pco.build_pv_cfg(pd.read_csv(pv_data))}


def process_csv(csv, overwrite=False, s11_linear=S11_LINEAR_PATH, pv_data=v2.PV_DATA_PATH,
                mac_tag_file=v2.MAC_TAG_FILE, delay_ns=DELAY_NS, alpha_ratio=v3.ALPHA_RATIO):
    csv = Path(csv)
    dst = csv.with_name(f"{csv.stem}{SUFFIX}.csv")
    if dst.exists() and not overwrite:
        return f"{csv.parent.name}: {dst.name} exists, skipped (--overwrite to redo)"
    t0 = time.time()
    cfg = load_hw_config_v4(s11_linear, pv_data)
    tag_mac, pv_ranges = pco.load_tag_mac_mapping(mac_tag_file), v3.load_pv_ranges(pv_data)
    cols = list(pd.read_csv(csv, nrows=0).columns)
    channels = channels_from_header(cols)
    out_cols = v3.v3_columns(cols, channels)

    errors = []
    tmp = dst.with_name(dst.name + ".tmp")
    n, flags = 0, pd.Series(dtype=int)
    with open(tmp, "w", newline="") as fh:
        for i, chunk in enumerate(v3.v2_rows(csv, channels, cfg, tag_mac, errors)):
            chunk = v3.transform_chunk(chunk, channels, tag_mac, pv_ranges, delay_ns, alpha_ratio)
            flags = flags.add(chunk[v3.PV_FLAG_COL].replace("", "in range").value_counts(), fill_value=0)
            chunk.reindex(columns=out_cols, fill_value="").to_csv(fh, index=False, header=(i == 0))
            n += len(chunk)
    os.replace(tmp, dst)
    msg = (f"{csv.parent.name}: {n} rows -> {dst.name} in {time.time() - t0:.0f}s, {len(errors)} failed; "
           f"PV range: " + ", ".join(f"{k} {int(v)}" for k, v in flags.items()))
    return msg + "".join(f"\n      {e}" for e in errors[:3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path, help="folder whose sub-directories each hold one experiment CSV")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="experiments processed in parallel")
    ap.add_argument("--overwrite", action="store_true", help=f"redo experiments that already have a {SUFFIX} CSV")
    ap.add_argument("--delay-ns", type=float, default=DELAY_NS,
                    help="extra real delay removed from every unidirectional phase (ns)")
    ap.add_argument("--alpha-ratio", type=float, default=v3.ALPHA_RATIO,
                    help="real / sim alpha-hat ratio; every unidirectional beta is divided by it")
    ap.add_argument("--s11-linear", type=Path, default=S11_LINEAR_PATH,
                    help="linear S11 calibration CSV (all_s11_linear.csv from vna_data_prc_linear.py)")
    ap.add_argument("--pv-data", type=Path, default=v2.PV_DATA_PATH,
                    help="PV calibration CSV (all_pv_polynomials.csv; all_pv_measurements.csv must sit next to it)")
    ap.add_argument("--mac-tag-file", type=Path, default=v2.MAC_TAG_FILE,
                    help="tag MAC <-> name mapping (mac-tag-mapping.json)")
    args = ap.parse_args()
    for f in (args.s11_linear, args.pv_data, args.mac_tag_file):
        if not f.is_file():
            ap.error(f"calibration file not found: {f}")
    if args.alpha_ratio <= 0:
        ap.error("--alpha-ratio must be > 0")

    csvs = v2.experiment_csvs(args.data_dir)
    print(f"{len(csvs)} experiments in {args.data_dir}, {args.jobs} jobs; S11 {args.s11_linear}; delay "
          f"{args.delay_ns:g} ns ({0.36 * args.delay_ns:.3f} deg/MHz), beta / {args.alpha_ratio:g}")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(process_csv, c, args.overwrite, args.s11_linear, args.pv_data, args.mac_tag_file,
                          args.delay_ns, args.alpha_ratio): c for c in csvs}
        for f in as_completed(futs):
            try:
                print("  " + f.result(), flush=True)
            except Exception as e:
                print(f"  {futs[f].parent.name}: FAILED {type(e).__name__}: {e}", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
