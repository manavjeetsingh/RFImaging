"""Load channel-wise voltage samples from the wall-distance collections (rfgen or bladeRF exciter)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIRS = {"rfgen": ROOT / "wall_dist_rfgen_data", "bladerf": ROOT / "wall_dist_bladerf_data"}
DEFAULT_PERCENTILE = 70.0   # bladeRF CSVs have no 'Aggregation Percentile' column

# raw: collection-time MPP windows; improvedv4: windows re-extracted by the robust MPP (reprocess_improvedv4.py)
VERSIONS = {"raw": "", "improvedv4": "_improvedv4"}
META = {"Rx": "Rx", "Tx": "Tx", "Frequency (MHz)": "freq_mhz", "Run Exp Num": "run", "MPP Repetition": "rep"}


def parse_array(s):
    return np.array(s.strip("[] \n").split(","), dtype=float)


def wall_cm(path):
    return float(re.match(r"(\d+(?:\.\d+)?)cm_", Path(path).name).group(1))


def list_csvs(source, version="raw"):
    """CSVs of one source, sorted by wall distance; repeated distances are all kept."""
    suffix = VERSIONS[version]
    keep = (lambda s: s.endswith(suffix)) if suffix else (lambda s: "_improvedv" not in s)
    csvs = [p for p in DATA_DIRS[source].glob("*cm_*.csv") if keep(p.stem)]
    return sorted(csvs, key=lambda p: (wall_cm(p), p.name))


def channels_in(cols):
    return sorted(int(c.split("_")[1]) for c in cols if re.fullmatch(r"Channel_\d+_voltages", c))


def load_csv(path, with_trace=False):
    """One row per MPP: Rx, Tx, freq_mhz, run, rep, percentile, samples {ch: mV array}, (+ trace)."""
    df = pd.read_csv(path)
    chans = channels_in(df.columns)
    out = df[list(META)].rename(columns=META)
    pct = df["Aggregation Percentile"] if "Aggregation Percentile" in df else DEFAULT_PERCENTILE
    out["percentile"] = pd.Series(pct, index=df.index).fillna(DEFAULT_PERCENTILE).astype(float)
    out["samples"] = [{ch: parse_array(df.at[i, f"Channel_{ch}_voltages"]) for ch in chans} for i in df.index]
    if with_trace:
        out["trace"] = df["Voltages (mV)"].map(parse_array)   # full Rx capture, all channels
    out.insert(0, "wall_cm", wall_cm(path))
    out.insert(0, "file", Path(path).stem.removesuffix(VERSIONS["improvedv4"]))
    return out


def load_source(source, version="raw", with_trace=False, walls=None):
    """All CSVs of 'rfgen' or 'bladerf' concatenated; walls = iterable of cm to keep (None = all)."""
    csvs = [p for p in list_csvs(source, version) if walls is None or wall_cm(p) in set(walls)]
    df = pd.concat([load_csv(p, with_trace) for p in csvs], ignore_index=True)
    df.insert(0, "source", source)
    return df


def samples_matrix(df, ch):
    """(n_rows, n_samples) of one channel, NaN-padded (window lengths differ slightly)."""
    arrs = [s[ch] for s in df["samples"]]
    out = np.full((len(arrs), max(map(len, arrs))), np.nan)
    for i, a in enumerate(arrs):
        out[i, :len(a)] = a
    return out
