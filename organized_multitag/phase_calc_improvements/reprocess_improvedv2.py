"""Rewrite every experiment CSV under a data folder with the improved v2 processing: everything v1 does (robust MPP
extraction + 70th-percentile channel aggregation, see reprocess_improvedv1.py) plus the S11 magnitude fix.

The S11 fix. The VNA calibration (all_s11_poly.csv, column "Amplituds") stores |S11| as log magnitude in dB (the VNA's
"Formatted Data" column, e.g. -0.8 dB), but phase_cal.cal_theta_et_al uses it as the linear magnitude a_k of the
least-squares basis [1, a_k cos(phi_k), a_k sin(phi_k)]. So the fit got a_k = -0.6 ... -1.7 instead of 0.83 ... 0.93:
the sign flips every basis vector (Unidirectional Phase +180 deg, which cancels in the mod-pi bidirectional theta), the
channels are weighted by up to 2.7x wrongly (a phase-dependent theta error of ~6 deg rms, up to ~14 deg) and beta comes
out ~0.74x too small. v2 converts the amplitude to linear, a_k = 10^(dB/20), before the fit; nothing else changes.

For each sub-directory of DATA_DIR holding an experiment CSV <name>.csv, writes <name>_improvedv2.csv next to it, with
the same columns as v1 (Channel_<k>_voltages / _median / _p70, Unidirectional Phase (deg) / V / beta, Spikes Replaced)
recomputed from 'Voltages (mV)', and every other column copied through as text. Compared with <name>_improvedv1.csv,
the channel columns and Spikes Replaced are identical; only the three Unidirectional columns change.

The simulated counterpart is roomsweeps_sim_processing/reestimate_sim_improvedv2.py (same fix in the sim's estimator).
Read the outputs with --data-version improvedv2 (roomsweeps_processing/roomsweeps_wall_distance.py and its users).

    python reprocess_improvedv2.py ../roomsweeps_data
    python reprocess_improvedv2.py ../roomsweeps_data --jobs 4 --overwrite
    python reprocess_improvedv2.py ../roomsweeps_data --vna-data /path/to/all_s11_poly.csv \
        --pv-data /path/to/all_pv_polynomials.csv --mac-tag-file /path/to/mac-tag-mapping.json
"""
import argparse
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import phase_calc_original as pco
from reprocess_improvedv1 import channels_from_header, output_columns, process_row, PHASE_COLS, SPIKE_COL

SUFFIX = "_improvedv2"
CHUNK_ROWS = 2000
VERSIONED = re.compile(r"_improvedv\d+(_p\d+)?$")   # outputs of any reprocess_improvedv<N>.py


def _firmware_dir():
    """BSTag-Firmware/data_collection: phase_calc_original's (macOS) path, else the usual checkouts in $HOME."""
    for d in (pco.FIRMWARE_DIR, Path.home() / "git/BSTag-Firmware/data_collection",
              Path.home() / "BSTag-Firmware/data_collection"):
        if Path(d).is_dir():
            return Path(d)
    return Path(pco.FIRMWARE_DIR)


FIRMWARE_DIR = _firmware_dir()
CALIB_DIR = FIRMWARE_DIR / "ribbn_scripts/src/ribbn_scripts/calibrations"
VNA_DATA_PATH = CALIB_DIR / "VNA_data_Sept2026/processed/all_s11_poly.csv"
PV_DATA_PATH = CALIB_DIR / "PV_data_Sept2026_705_995_-7/processed/all_pv_polynomials.csv"
MAC_TAG_FILE = FIRMWARE_DIR / "mac-tag-mapping.json"


def linearize_s11(cfg):
    """cfg with every cfg['s11'][mac][channel]['amp'] converted from dB to linear |S11| (in place, returned).

    Refuses an amplitude that is already linear: a dB value of a passive load is <= 0, while |S11| > 0, so an all-positive
    sweep means the calibration was converted before (converting twice would silently give ~1.0 everywhere)."""
    for mac, chans in cfg['s11'].items():
        for ch, s11 in chans.items():
            amp = np.asarray(s11['amp'], float)
            if np.all(amp > 0):
                raise ValueError(f"S11 amplitude of {mac} channel {ch} is all positive ({amp.min():.3g} … "
                                 f"{amp.max():.3g}): already linear, not dB")
            s11['amp'] = 10 ** (amp / 20)
    return cfg


def load_hw_config_v2(vna_data=VNA_DATA_PATH, pv_data=PV_DATA_PATH):
    """phase_calc_original.load_hw_config with linear S11 magnitudes."""
    return linearize_s11(pco.load_hw_config(vna_data, pv_data))


def experiment_csvs(data_dir):
    """The one collected experiment CSV of each sub-directory (ignoring every _improvedv<N> output)."""
    out = []
    for sub in sorted((p for p in Path(data_dir).iterdir() if p.is_dir()), key=lambda p: (len(p.name), p.name)):
        csvs = [c for c in sub.glob("*.csv") if not VERSIONED.search(c.stem)]
        if len(csvs) != 1:
            print(f"  skip {sub.name}: {len(csvs)} experiment CSVs ({[c.name for c in csvs]})")
            continue
        out.append(csvs[0])
    return out


def process_csv(csv, overwrite=False, vna_data=VNA_DATA_PATH, pv_data=PV_DATA_PATH, mac_tag_file=MAC_TAG_FILE):
    csv = Path(csv)
    dst = csv.with_name(f"{csv.stem}{SUFFIX}.csv")
    if dst.exists() and not overwrite:
        return f"{csv.parent.name}: {dst.name} exists, skipped (--overwrite to redo)"
    t0 = time.time()
    cfg, tag_mac = load_hw_config_v2(vna_data, pv_data), pco.load_tag_mac_mapping(mac_tag_file)
    cols = list(pd.read_csv(csv, nrows=0).columns)
    channels = channels_from_header(cols)
    out_cols = output_columns(cols, channels)
    recomputed = PHASE_COLS + [SPIKE_COL] + [f"Channel_{k}_{s}" for k in channels for s in ("voltages", "median", "p70")]

    tmp = dst.with_name(dst.name + ".tmp")
    n = failed = 0
    first_errors = []
    reader = pd.read_csv(csv, dtype=str, keep_default_na=False, chunksize=CHUNK_ROWS)
    with open(tmp, "w", newline="") as fh:
        for i, chunk in enumerate(reader):
            rows = []
            for r in chunk.to_dict("records"):
                try:
                    r.update(process_row(r, channels, cfg, tag_mac))   # v1's row processing, on the linear-S11 cfg
                except Exception as e:
                    failed += 1
                    if len(first_errors) < 3:
                        first_errors.append(f"{r.get('Rx')} <- {r.get('Tx')} run {r.get('Run Exp Num')}: "
                                            f"{type(e).__name__}: {e}")
                    r.update({c: "" for c in recomputed})
                rows.append(r)
            pd.DataFrame(rows, columns=out_cols).to_csv(fh, index=False, header=(i == 0))
            n += len(rows)
    os.replace(tmp, dst)
    msg = f"{csv.parent.name}: {n} rows -> {dst.name} in {time.time() - t0:.0f}s, {failed} failed"
    return msg + "".join(f"\n      {e}" for e in first_errors)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path, help="folder whose sub-directories each hold one experiment CSV")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="experiments processed in parallel")
    ap.add_argument("--overwrite", action="store_true", help=f"redo experiments that already have a {SUFFIX} CSV")
    ap.add_argument("--vna-data", type=Path, default=VNA_DATA_PATH, help="VNA S11 calibration CSV (all_s11_poly.csv)")
    ap.add_argument("--pv-data", type=Path, default=PV_DATA_PATH, help="PV calibration CSV (all_pv_polynomials.csv)")
    ap.add_argument("--mac-tag-file", type=Path, default=MAC_TAG_FILE,
                    help="tag MAC <-> name mapping (mac-tag-mapping.json)")
    args = ap.parse_args()
    for f in (args.vna_data, args.pv_data, args.mac_tag_file):
        if not f.is_file():
            ap.error(f"calibration file not found: {f}")

    csvs = experiment_csvs(args.data_dir)
    print(f"{len(csvs)} experiments in {args.data_dir}, {args.jobs} jobs")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(process_csv, c, args.overwrite, args.vna_data, args.pv_data, args.mac_tag_file): c
                for c in csvs}
        for f in as_completed(futs):
            try:
                print("  " + f.result(), flush=True)
            except Exception as e:
                print(f"  {futs[f].parent.name}: FAILED {type(e).__name__}: {e}", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
