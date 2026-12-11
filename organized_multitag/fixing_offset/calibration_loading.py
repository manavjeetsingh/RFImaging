"""PV + S11 calibration, same files as BSTag-Firmware collection.py (ribbn_scripts.processing.calibration)."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

FIRMWARE_DIR = Path("/home/manaj/BSTag-Firmware/data_collection")
CALIB_DIR = FIRMWARE_DIR / "ribbn_scripts/src/ribbn_scripts/calibrations"
S11_PATH = CALIB_DIR / "VNA_data_Sept2026/processed/all_s11_linear.csv"
PV_PATH = CALIB_DIR / "PV_data_Sept2026_705_995_-7/processed/all_pv_polynomials.csv"
MAC_TAG_FILE = FIRMWARE_DIR / "mac-tag-mapping.json"

S11_AMP_COL = "Amp_lin"   # linear |S11|; all_s11_poly.csv "Amplituds" is dB, don't use
LINEAR_MAX = 1.05     # passive load: |S11| <= 1 (+margin)


def _mac(s):
    return s.replace("_", ":")


def build_s11_cfg(vna_data):
    """cfg['s11'][mac][channel] = {'freq' Hz, 'phase' rad, 'amp' linear}."""
    missing = {"Tag MAC", "Channel", "Frequencies", "Phases", S11_AMP_COL} - set(vna_data.columns)
    if missing:
        raise ValueError(f"S11 calibration missing {sorted(missing)} (need all_s11_linear.csv)")
    out = {}
    for _, r in vna_data.iterrows():
        freq = np.array(ast.literal_eval(r["Frequencies"]), dtype=float)
        phase = np.deg2rad(np.array(ast.literal_eval(r["Phases"]), dtype=float))
        amp = np.array(ast.literal_eval(r[S11_AMP_COL]), dtype=float)
        if not (np.all(amp > 0) and amp.max() <= LINEAR_MAX):
            raise ValueError(f"S11 {r['Tag MAC']} ch{r['Channel']}: amp {amp.min():.3g}..{amp.max():.3g} not linear")
        out.setdefault(_mac(r["Tag MAC"]), {})[int(r["Channel"])] = {"freq": freq, "phase": phase, "amp": amp}
    return out


def build_pv_cfg(pv_data):
    """cfg['pv'][mac][freq Hz] = {'polynomial', 'inverse'}; polynomial maps ln(mV) -> dBm."""
    out = {}
    for _, r in pv_data.iterrows():
        out.setdefault(_mac(r["Tag MAC"]), {})[float(r["Frequency"]) * 1e6] = {
            "polynomial": np.array(ast.literal_eval(r["Polynomial"])),
            "inverse": np.array(ast.literal_eval(r["Inverse"])),
        }
    return out


def load_hw_config(s11_path=S11_PATH, pv_path=PV_PATH, verbose=True):
    """{'s11': ..., 'pv': ...}, the cfg cal_theta_et_al takes."""
    cfg = {"s11": build_s11_cfg(pd.read_csv(s11_path)),
           "pv": build_pv_cfg(pd.read_csv(pv_path))}
    if verbose:
        print(f"S11 {s11_path.parent.parent.name} ({S11_AMP_COL}), PV {pv_path.parent.parent.name}")
    return cfg


def load_tag_mac_mapping(mac_tag_file=MAC_TAG_FILE):
    """{'Tag1': '98:A3:...', ...}; CSVs name tags, calibration is keyed by MAC."""
    with open(mac_tag_file) as f:
        return {v: k for k, v in json.load(f).items()}
