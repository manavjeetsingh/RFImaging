"""Rewrite every experiment CSV under a data folder with the improved v3 processing: v2 (= v1's robust MPP extraction
and 70th-percentile channel aggregation + linear S11 magnitude, see reprocess_improvedv2.py), then the observed
real -> simulated transformation of the phase and the attenuation, so the real data looks like the simulation.

The transformation (constants measured on v2 real vs v2 sim, the 17 real layouts, 1785 paired links, exciter 0):

  phase   Real theta-hat rises faster with frequency than the sim by a constant 0.954 deg/MHz at every link length
          (the distance dependence itself matches free space): an extra delay tau = 2.65 ns that every tag shows
          (per-tag fit 1.7-3.2 ns, noisy), i.e. un-modelled antenna/feed delay of the Tx tag, which the VNA S11 (board
          only) doesn't contain. v3 removes it from every unidirectional phase:
              Phase_v3 = Phase_v2 - 360 * f * tau      (deg, f in Hz, wrapped to (-180, 180])
          The bidirectional theta-hat = ((Phase_ab + Phase_ba) / 2) mod 180 then loses the same 360 * f * tau.
  attn    Real alpha-hat = 1/2 (beta_a / V_b + beta_b / V_a) is 0.481x the sim's at every length and in every
          experiment (likely tag antenna efficiency). v3 divides every unidirectional beta by that ratio, so alpha-hat
          is divided by it too; V is unchanged.

Both are global (one tau, one ratio for every tag; --delay-ns / --alpha-ratio change them). No row is dropped.

Each row also gets "PV Out Of Range", from the Rx tag's PV calibration sweep at the row's frequency
(all_pv_measurements.csv next to --pv-data), judged on the Channel_<k>_p70 values the phase uses:
    clipped  a channel at the ADC ceiling (>= 2490 mV)
    above    a channel above the PV sweep's highest voltage (dBm from an extrapolated fit)
    below    a channel below the PV sweep's lowest voltage
    (empty)  inside the calibrated range
The values are flagged only, never blanked.

For each sub-directory of DATA_DIR holding an experiment CSV <name>.csv, writes <name>_improvedv3.csv next to it with
v2's columns, where Unidirectional Phase (deg) and Unidirectional beta hold the transformed values, plus:
    Unidirectional Phase v2 (deg), Unidirectional beta v2   the untransformed v2 values
    PV Out Of Range                                          see above
--from-v2 takes the v2 columns from an existing <name>_improvedv2.csv instead of recomputing them from the traces
(identical values, seconds instead of minutes). Compare v3 real with the sim's improvedv2 data (linear S11, no
transformation needed). Read the outputs with --data-version improvedv3.

    python reprocess_improvedv3.py ../roomsweeps_data
    python reprocess_improvedv3.py ../roomsweeps_data --from-v2 --overwrite
    python reprocess_improvedv3.py ../roomsweeps_data --delay-ns 2.65 --alpha-ratio 0.481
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
from reprocess_improvedv1 import (channels_from_header, output_columns, process_row, agg_name, PERCENTILE, PHASE_COLS,
                                  SPIKE_COL)

SUFFIX = "_improvedv3"
CHUNK_ROWS = 2000

DELAY_NS = 2.65          # extra real delay: 0.954 deg/MHz real - sim slope (v2 vs v2) / 360
ALPHA_RATIO = 0.481      # real / sim alpha-hat (v2 vs v2), median over paired links
CLIP_MV = 2490.0         # ADC ceiling is 2500 mV

PHASE_COL, V_COL, BETA_COL = PHASE_COLS
FREQ_COL = "Frequency (MHz)"
PHASE_V2_COL, BETA_V2_COL = "Unidirectional Phase v2 (deg)", "Unidirectional beta v2"
PV_FLAG_COL = "PV Out Of Range"


def load_pv_ranges(pv_data):
    """{(MAC 'AA:BB:..', freq MHz): (lowest, highest mV)} of each tag's PV calibration sweep."""
    meas = Path(pv_data).with_name("all_pv_measurements.csv")
    if not meas.is_file():
        raise FileNotFoundError(f"{meas}: PV sweeps (written by pv_data_processing.py next to {Path(pv_data).name}) "
                                f"are needed for the {PV_FLAG_COL!r} column")
    out = {}
    for _, r in pd.read_csv(meas).iterrows():
        v = np.asarray(ast.literal_eval(r["Voltage (mV)"]), float)
        out[(r["Tag MAC"].replace("_", ":"), int(r["Frequency"]))] = (v.min(), v.max())
    return out


def _num(col):
    return pd.to_numeric(col, errors="coerce")


def _text(x):
    """Floats -> text as the other columns are written (repr), NaN -> empty."""
    return [repr(float(v)) if np.isfinite(v) else "" for v in x]


def transform_chunk(df, channels, tag_mac, pv_ranges, delay_ns, alpha_ratio, q=PERCENTILE):
    """Add the v3 columns to a chunk of v2 rows (all text) in place. The PV flag is judged on Channel_<k>_p<q>."""
    f_mhz = _num(df[FREQ_COL]).to_numpy()
    phase, beta = _num(df[PHASE_COL]).to_numpy(), _num(df[BETA_COL]).to_numpy()
    df[PHASE_V2_COL], df[BETA_V2_COL] = df[PHASE_COL], df[BETA_COL]
    shifted = phase - 360.0 * f_mhz * 1e6 * delay_ns * 1e-9
    df[PHASE_COL] = _text(180.0 - (180.0 - shifted) % 360.0)          # wrap to (-180, 180]
    df[BETA_COL] = _text(beta / alpha_ratio)

    agg_mv = np.column_stack([_num(df[f"Channel_{k}_{agg_name(q)}"]).to_numpy() for k in channels])
    lo_hi = np.array([pv_ranges.get((tag_mac.get(rx, ""), int(f)) if np.isfinite(f) else None, (np.nan, np.nan))
                      for rx, f in zip(df["Rx"], f_mhz)])
    with np.errstate(invalid="ignore"):
        flag = np.where((agg_mv >= CLIP_MV).any(1), "clipped",
                        np.where((agg_mv > lo_hi[:, 1:2]).any(1), "above",
                                 np.where((agg_mv < lo_hi[:, 0:1]).any(1), "below", "")))
    df[PV_FLAG_COL] = flag
    return df


def v3_columns(cols, channels, q=PERCENTILE):
    has_v2_cols = any(c.startswith("Channel_") and c.endswith("_p70") for c in cols)   # a v2 CSV (--from-v2)
    base = cols if has_v2_cols else output_columns(cols, channels, q)
    return [c for c in base if c not in (PHASE_V2_COL, BETA_V2_COL, PV_FLAG_COL)] + [PHASE_V2_COL, BETA_V2_COL,
                                                                                      PV_FLAG_COL]


def v2_rows(csv, channels, cfg, tag_mac, errors, q=PERCENTILE):
    """Chunks of v2 rows recomputed from the traces of the collected CSV (reprocess_improvedv2's processing), with the
    q-th percentile channel aggregate."""
    recomputed = PHASE_COLS + [SPIKE_COL] + [f"Channel_{k}_{s}" for k in channels
                                             for s in ("voltages", "median", agg_name(q))]
    for chunk in pd.read_csv(csv, dtype=str, keep_default_na=False, chunksize=CHUNK_ROWS):
        rows = []
        for r in chunk.to_dict("records"):
            try:
                r.update(process_row(r, channels, cfg, tag_mac, q))
            except Exception as e:
                errors.append(f"{r.get('Rx')} <- {r.get('Tx')} run {r.get('Run Exp Num')}: {type(e).__name__}: {e}")
                r.update({c: "" for c in recomputed})
            rows.append(r)
        yield pd.DataFrame(rows)


def process_csv(csv, overwrite=False, from_v2=False, vna_data=v2.VNA_DATA_PATH, pv_data=v2.PV_DATA_PATH,
                mac_tag_file=v2.MAC_TAG_FILE, delay_ns=DELAY_NS, alpha_ratio=ALPHA_RATIO):
    csv = Path(csv)
    dst = csv.with_name(f"{csv.stem}{SUFFIX}.csv")
    if dst.exists() and not overwrite:
        return f"{csv.parent.name}: {dst.name} exists, skipped (--overwrite to redo)"
    t0 = time.time()
    tag_mac, pv_ranges = pco.load_tag_mac_mapping(mac_tag_file), load_pv_ranges(pv_data)
    errors = []
    if from_v2:
        src = csv.with_name(f"{csv.stem}{v2.SUFFIX}.csv")
        if not src.is_file():
            raise FileNotFoundError(f"--from-v2: no {src.name} (run reprocess_improvedv2.py first)")
        cols = list(pd.read_csv(src, nrows=0).columns)
        chunks = pd.read_csv(src, dtype=str, keep_default_na=False, chunksize=CHUNK_ROWS)
    else:
        src = csv
        cols = list(pd.read_csv(csv, nrows=0).columns)
        chunks = v2_rows(csv, channels_from_header(cols), v2.load_hw_config_v2(vna_data, pv_data), tag_mac, errors)
    channels = channels_from_header(cols)
    out_cols = v3_columns(cols, channels)

    tmp = dst.with_name(dst.name + ".tmp")
    n, flags = 0, pd.Series(dtype=int)
    with open(tmp, "w", newline="") as fh:
        for i, chunk in enumerate(chunks):
            chunk = transform_chunk(chunk, channels, tag_mac, pv_ranges, delay_ns, alpha_ratio)
            flags = flags.add(chunk[PV_FLAG_COL].replace("", "in range").value_counts(), fill_value=0)
            chunk.reindex(columns=out_cols, fill_value="").to_csv(fh, index=False, header=(i == 0))
            n += len(chunk)
    os.replace(tmp, dst)
    msg = (f"{csv.parent.name}: {n} rows from {src.name} -> {dst.name} in {time.time() - t0:.0f}s, "
           f"{len(errors)} failed; PV range: " + ", ".join(f"{k} {int(v)}" for k, v in flags.items()))
    return msg + "".join(f"\n      {e}" for e in errors[:3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path, help="folder whose sub-directories each hold one experiment CSV")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="experiments processed in parallel")
    ap.add_argument("--overwrite", action="store_true", help=f"redo experiments that already have a {SUFFIX} CSV")
    ap.add_argument("--from-v2", action="store_true",
                    help=f"transform the existing {v2.SUFFIX} CSVs instead of recomputing v2 from the traces")
    ap.add_argument("--delay-ns", type=float, default=DELAY_NS,
                    help="extra real delay removed from every unidirectional phase (ns)")
    ap.add_argument("--alpha-ratio", type=float, default=ALPHA_RATIO,
                    help="real / sim alpha-hat ratio; every unidirectional beta is divided by it")
    ap.add_argument("--vna-data", type=Path, default=v2.VNA_DATA_PATH, help="VNA S11 calibration CSV (all_s11_poly.csv)")
    ap.add_argument("--pv-data", type=Path, default=v2.PV_DATA_PATH,
                    help="PV calibration CSV (all_pv_polynomials.csv; all_pv_measurements.csv must sit next to it)")
    ap.add_argument("--mac-tag-file", type=Path, default=v2.MAC_TAG_FILE,
                    help="tag MAC <-> name mapping (mac-tag-mapping.json)")
    args = ap.parse_args()
    for f in (args.vna_data, args.pv_data, args.mac_tag_file):
        if not f.is_file():
            ap.error(f"calibration file not found: {f}")
    if args.alpha_ratio <= 0:
        ap.error("--alpha-ratio must be > 0")

    csvs = v2.experiment_csvs(args.data_dir)
    print(f"{len(csvs)} experiments in {args.data_dir}, {args.jobs} jobs; delay {args.delay_ns:g} ns "
          f"({0.36 * args.delay_ns:.3f} deg/MHz), beta / {args.alpha_ratio:g}"
          + ("; from the v2 CSVs" if args.from_v2 else ""))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(process_csv, c, args.overwrite, args.from_v2, args.vna_data, args.pv_data,
                          args.mac_tag_file, args.delay_ns, args.alpha_ratio): c for c in csvs}
        for f in as_completed(futs):
            try:
                print("  " + f.result(), flush=True)
            except Exception as e:
                print(f"  {futs[f].parent.name}: FAILED {type(e).__name__}: {e}", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
