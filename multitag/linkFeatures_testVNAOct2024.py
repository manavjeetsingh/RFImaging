import os, glob, re, sys
import numpy as np
import pandas as pd

import linkFeatures_linPhaseCalc as base

# TEST variant of linkFeatures_linPhaseCalc.py.
# Usage: python linkFeatures_testVNAOct2024.py [root_dir] [out.csv]
#
#   Identical to linkFeatures_linPhaseCalc.py (phase, V, beta recomputed from the six saved channel
#   medians with cal_theta_et_al's least squares; PV calibration and tag->MAC mapping from the 2026
#   collection), except that the Tx tag's S11 comes from the OLD VNA_Oct2024 sweeps instead of
#   VNA_data_Sept2026/processed/all_s11_linear.csv.
#
#   VNA_Oct2024 only has two tags (tag4, tag5), which are not the 2026 tags. Their S11 is recycled
#   across all data tags: each data tag is assigned one of them by its alias number (odd -> tag4,
#   even -> tag5; see S11_FOR_TAG). Treat the result as a test of how sensitive the features are to
#   the S11 calibration, not as a correct calibration of any tag.
#
#   The raw VNA files are read directly: "Formatted Data" is linear |S11| in this folder (checked:
#   every value in (0, 1.05]), "Formatted Data.1" is phase in degrees, and frequencies are filtered to
#   700 MHz < f < 3000 MHz as in vna_data_prc_phase.py / vna_data_prc_linear.py.
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "link_features_vnaOct2024.csv")

VNA_DIR = os.path.join(base.CALIB_DIR, "VNA_Oct2024")
VNA_PWR = 15
FMIN, FMAX = 700e6, 3000e6
LINEAR_MAX = 1.05
FILE_RE = re.compile(r"^(?P<tag>.+)_channel_b'ch_(?P<ch>\d+)'_vna_pwr_(?P<pwr>\d+)\.csv$")

# Data tag name -> VNA_Oct2024 tag whose S11 it borrows (alternating by alias number).
VNA_TAGS = ["tag4", "tag5"]
S11_FOR_TAG = {name: VNA_TAGS[(num - 1) % len(VNA_TAGS)] for name, num in base.ALIAS.items()}


def load_vna_oct2024(folder=VNA_DIR, pwr=VNA_PWR):
    """{vna_tag: {channel: {'freq' (Hz), 'phase' (rad), 'amp' (linear)}}} from the raw sweep CSVs."""
    s11 = {}
    for fname in sorted(os.listdir(folder)):
        m = FILE_RE.match(fname)
        if not m or int(m["pwr"]) != pwr:
            continue
        df = pd.read_csv(os.path.join(folder, fname))
        df = df[(FMIN < df["Frequency"]) & (df["Frequency"] < FMAX)]
        amp = df[" Formatted Data"].to_numpy(float)
        if not (np.all(amp > 0) and amp.max() <= LINEAR_MAX):
            raise ValueError(f"{fname}: amplitude {amp.min():.4g}..{amp.max():.4g} is not linear |S11|")
        s11.setdefault(m["tag"], {})[int(m["ch"])] = {
            "freq": df["Frequency"].to_numpy(float),
            "phase": np.deg2rad(df[" Formatted Data.1"].to_numpy(float)),
            "amp": amp,
        }
    return s11


def load_hw_config(tag_mac):
    """PV from the 2026 calibration; S11 per data-tag MAC taken from its assigned VNA_Oct2024 tag."""
    vna = load_vna_oct2024()
    missing = set(S11_FOR_TAG.values()) - vna.keys()
    if missing:
        raise KeyError(f"VNA_Oct2024 has no sweeps for {sorted(missing)}")
    cfg = base.load_hw_config()
    cfg["s11"] = {tag_mac[name]: vna[vtag] for name, vtag in S11_FOR_TAG.items()}
    return cfg


if __name__ == "__main__":
    tag_mac = base.load_tag_mac_mapping()
    cfg = load_hw_config(tag_mac)
    print("S11 source per data tag:", S11_FOR_TAG)
    files = sorted(glob.glob(os.path.join(ROOT, "*", base.PATTERN)))
    files = [f for f in files if f.endswith(".csv")]
    out = pd.concat([base.process(f, cfg, tag_mac) for f in files], ignore_index=True)
    out["experiment"] = out["experiment"].astype(int)
    out = out.sort_values(["experiment", "tagA_num", "tagB_num", base.RUN, base.FREQ], ignore_index=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"{len(files)} files -> {len(out)} link rows saved to {OUT_PATH}")
