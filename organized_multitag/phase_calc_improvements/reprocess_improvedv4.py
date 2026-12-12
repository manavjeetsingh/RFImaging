"""Rewrite every experiment CSV under a data folder with the improved v4 processing: v3 (v1's robust MPP extraction and
70th-percentile channel aggregation, linear S11 magnitude, then the real -> simulated phase delay / attenuation ratio
transformation, see reprocess_improvedv3.py), with the S11 calibration read from all_s11_linear.csv and a 2.5 ns
hardware delay (v3: 2.65 ns).

The S11 source. v2/v3 read all_s11_poly.csv, whose "Amplituds" column holds |S11| in dB for the 2025+ VNA folders, and
convert it with a_k = 10^(dB/20) (reprocess_improvedv2.linearize_s11). v4 reads the "Amp_lin" column of
all_s11_linear.csv (written by calibrations/vna_data_prc_linear.py, which detects the VNA's unit per raw sweep and
stores both Amp_dB and Amp_lin), so no unit is assumed here. Frequencies and Phases are used as before: phase in deg ->
rad, unwrapped and interpolated at the row's frequency by phase_calc_original.cal_theta_et_al.

The delay (--delay-in, default s11). "s11": the 2.5 ns is applied where it physically is, to the Tx reflection
coefficient, Gamma_ant(f) = Gamma_VNA(f) * exp(-j 2 pi f tau), and the six-state fit uses the load term
1 - Gamma_ant (phase / amp = np.angle / np.abs of it), as fixing_offset/calibration_loading.build_s11_cfg and
real_ellipse_data.tag_states do; nothing is subtracted from the phase afterwards. "phase" (the original v4): the fit
uses Gamma_VNA itself and DELAY_NS is removed from every unidirectional phase (Phase - 360 * f * tau, as in v3); with
Gamma itself the two placements give the same phase, with 1 - Gamma they do not. The value is
measured on the multitag ranging data against ground-truth distances: the unwrapped link phase gives d + c * 2.5 ns
(~ +0.75 m) at every link length with the linear S11, and removing 2.5 ns brings the unwrap error from ~76 cm to ~14 cm
(median). v3's 2.65 ns was fitted against the simulation (real - sim slope) instead. collection.py applies the same
2.5 ns at collection time (its HW_DELAY_NS), so the live "Unidirectional Phase (deg)" of new data already has it removed;
v4 recomputes from the traces and does not depend on that column. The beta / --alpha-ratio scaling is v3's, unchanged.

The channel aggregate. BladeRF collections use the 70th percentile of each channel's samples (Channel_<k>_p70); the
RF-generator collections take the 30th percentile and record it in their 'Aggregation Percentile' column. v4 uses the
percentile the collection CSV records (70 when it has no such column; --percentile overrides) and stores it as
Channel_<k>_p<q> (p70 or p30); real_ellipse_data.read_processed_csv picks up whichever the CSV holds.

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
    python reprocess_improvedv4.py ../wall_dist_rfgen_data --flat        # one CSV per position, no sub-directories
"""
import argparse
import ast
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import phase_calc_original as pco
import reprocess_improvedv2 as v2
import reprocess_improvedv3 as v3
from reprocess_improvedv1 import channels_from_header, PERCENTILE

SUFFIX = "_improvedv4"
DELAY_NS = 2.5           # hardware delay removed from every unidirectional phase (ns); v3.DELAY_NS is 2.65
S11_LINEAR_PATH = v2.CALIB_DIR / "VNA_data_Sept2026/processed/all_s11_linear.csv"
LINEAR_MAX = 1.05        # a passive load has |S11| <= 1 (same margin as vna_data_prc_linear.py)
PERCENTILE_COL = "Aggregation Percentile"   # written by the RF-generator collection (30)


def collection_percentile(csv, default=PERCENTILE):
    """The channel-aggregate percentile a collection CSV records in its 'Aggregation Percentile' column (one value per
    file), else default (70, the bladeRF pipeline's)."""
    if PERCENTILE_COL not in pd.read_csv(csv, nrows=0).columns:
        return float(default)
    q = pd.to_numeric(pd.read_csv(csv, usecols=[PERCENTILE_COL])[PERCENTILE_COL], errors="coerce").dropna().unique()
    if len(q) != 1:
        raise ValueError(f"{Path(csv).name}: {PERCENTILE_COL} holds {sorted(q)}, expected one value")
    return float(q[0])


def build_s11_cfg_linear(s11_linear, s11_delay_ns=None):
    """cfg['s11'][mac][channel] = {'freq' (Hz), 'phase' (rad), 'amp' (linear)} from all_s11_linear.csv.
    s11_delay_ns None: Gamma_VNA as measured (the original v4). A number: the load term 1 - Gamma_ant with
    Gamma_ant = Gamma_VNA * exp(-j 2 pi f s11_delay_ns), as calibration_loading.build_s11_cfg."""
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
        if s11_delay_ns is not None:
            g = 1 - amp * np.exp(1j * (phase - 2 * np.pi * freq * s11_delay_ns * 1e-9))   # 1 - Gamma_ant
            phase, amp = np.angle(g), np.abs(g)
        out.setdefault(r["Tag MAC"].replace("_", ":"), {})[int(r["Channel"])] = {"freq": freq, "phase": phase,
                                                                                 "amp": amp}
    return out


def load_hw_config_v4(s11_linear=S11_LINEAR_PATH, pv_data=v2.PV_DATA_PATH, s11_delay_ns=None):
    return {"s11": build_s11_cfg_linear(s11_linear, s11_delay_ns), "pv": pco.build_pv_cfg(pd.read_csv(pv_data))}


def process_csv(csv, overwrite=False, s11_linear=S11_LINEAR_PATH, pv_data=v2.PV_DATA_PATH,
                mac_tag_file=v2.MAC_TAG_FILE, delay_ns=DELAY_NS, alpha_ratio=v3.ALPHA_RATIO, percentile=None,
                suffix=SUFFIX, delay_in="s11"):
    """delay_in: "s11" (delay_ns in the Tx S11, 1 - Gamma_ant, phase not shifted) or "phase" (the original v4).
    percentile: channel aggregate (None: the CSV's 'Aggregation Percentile', else 70). suffix: output name
    <stem><suffix>.csv, e.g. "_improvedv4_p30" to keep a forced-percentile version next to the default one."""
    csv = Path(csv)
    dst = csv.with_name(f"{csv.stem}{suffix}.csv")
    if dst.exists() and not overwrite:
        return f"{csv.parent.name}: {dst.name} exists, skipped (--overwrite to redo)"
    t0 = time.time()
    if delay_in not in ("s11", "phase"):
        raise ValueError(f"delay_in must be 's11' or 'phase', not {delay_in!r}")
    cfg = load_hw_config_v4(s11_linear, pv_data, delay_ns if delay_in == "s11" else None)
    phase_delay_ns = 0.0 if delay_in == "s11" else delay_ns
    tag_mac, pv_ranges = pco.load_tag_mac_mapping(mac_tag_file), v3.load_pv_ranges(pv_data)
    cols = list(pd.read_csv(csv, nrows=0).columns)
    channels = channels_from_header(cols)
    q = collection_percentile(csv) if percentile is None else float(percentile)
    out_cols = v3.v3_columns(cols, channels, q)

    errors = []
    tmp = dst.with_name(dst.name + ".tmp")
    n, flags = 0, pd.Series(dtype=int)
    with open(tmp, "w", newline="") as fh:
        for i, chunk in enumerate(v3.v2_rows(csv, channels, cfg, tag_mac, errors, q)):
            chunk = v3.transform_chunk(chunk, channels, tag_mac, pv_ranges, phase_delay_ns, alpha_ratio, q)
            flags = flags.add(chunk[v3.PV_FLAG_COL].replace("", "in range").value_counts(), fill_value=0)
            chunk.reindex(columns=out_cols, fill_value="").to_csv(fh, index=False, header=(i == 0))
            n += len(chunk)
    os.replace(tmp, dst)
    msg = (f"{csv.parent.name}: {n} rows -> {dst.name} (p{q:g}, {delay_ns:g} ns in {delay_in}) in {time.time() - t0:.0f}s, {len(errors)} failed; "
           f"PV range: " + ", ".join(f"{k} {int(v)}" for k, v in flags.items()))
    return msg + "".join(f"\n      {e}" for e in errors[:3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path, help="folder whose sub-directories each hold one experiment CSV")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="experiments processed in parallel")
    ap.add_argument("--overwrite", action="store_true", help=f"redo experiments that already have a {SUFFIX} CSV")
    ap.add_argument("--delay-ns", type=float, default=DELAY_NS,
                    help="switch -> antenna hardware delay (ns), applied where --delay-in says")
    ap.add_argument("--delay-in", choices=("s11", "phase"), default="s11",
                    help="s11: Gamma_ant = Gamma e^{-j2pi f tau} and the fit uses 1 - Gamma_ant (default); "
                         "phase: the original v4 (Gamma itself, tau removed from the phase)")
    ap.add_argument("--alpha-ratio", type=float, default=v3.ALPHA_RATIO,
                    help="real / sim alpha-hat ratio; every unidirectional beta is divided by it")
    ap.add_argument("--s11-linear", type=Path, default=S11_LINEAR_PATH,
                    help="linear S11 calibration CSV (all_s11_linear.csv from vna_data_prc_linear.py)")
    ap.add_argument("--pv-data", type=Path, default=v2.PV_DATA_PATH,
                    help="PV calibration CSV (all_pv_polynomials.csv; all_pv_measurements.csv must sit next to it)")
    ap.add_argument("--mac-tag-file", type=Path, default=v2.MAC_TAG_FILE,
                    help="tag MAC <-> name mapping (mac-tag-mapping.json)")
    ap.add_argument("--percentile", type=float, default=None,
                    help=f"channel aggregate percentile (default: the CSV's '{PERCENTILE_COL}' column, else 70)")
    ap.add_argument("--flat", action="store_true",
                    help="data_dir holds the experiment CSVs itself (one per position), not one per sub-directory")
    args = ap.parse_args()
    for f in (args.s11_linear, args.pv_data, args.mac_tag_file):
        if not f.is_file():
            ap.error(f"calibration file not found: {f}")
    if args.alpha_ratio <= 0:
        ap.error("--alpha-ratio must be > 0")

    csvs = (sorted(c for c in args.data_dir.glob("*.csv") if not re.search(r"_improvedv\d+(_p\d+)?$", c.stem)) if args.flat
            else v2.experiment_csvs(args.data_dir))
    print(f"{len(csvs)} experiments in {args.data_dir}, {args.jobs} jobs; S11 {args.s11_linear}; delay "
          f"{args.delay_ns:g} ns in {args.delay_in}, beta / {args.alpha_ratio:g}")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(process_csv, c, args.overwrite, args.s11_linear, args.pv_data, args.mac_tag_file,
                          args.delay_ns, args.alpha_ratio, args.percentile, SUFFIX, args.delay_in): c for c in csvs}
        for f in as_completed(futs):
            try:
                print("  " + f.result(), flush=True)
            except Exception as e:
                print(f"  {futs[f].parent.name}: FAILED {type(e).__name__}: {e}", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
