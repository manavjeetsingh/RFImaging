"""PV + S11 calibration, same files as BSTag-Firmware collection.py (ribbn_scripts.processing.calibration)."""
import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# ribbn_scripts checkout: pass ribbn_dir to the loaders, or set $RIBBN_SCRIPTS_DIR; else first existing candidate.
RIBBN_CANDIDATES = (Path("/Users/manavjeet/git/BSTag-Firmware/data_collection/ribbn_scripts"),
                    Path("/home/manaj/BSTag-Firmware/data_collection/ribbn_scripts"))
S11_REL = "VNA_data_Sept2026/processed/all_s11_poly.csv"   # raw VNA sweep: Phases (deg), Amplituds (dB)
PV_REL = "PV_data_Sept2026_705_995_-7/processed/all_pv_polynomials.csv"


def ribbn_scripts_dir(ribbn_dir=None):
    if ribbn_dir is None:
        ribbn_dir = os.environ.get("RIBBN_SCRIPTS_DIR") or next((d for d in RIBBN_CANDIDATES if d.is_dir()), None)
    if ribbn_dir is None or not Path(ribbn_dir).is_dir():
        raise FileNotFoundError(f"ribbn_scripts dir not found ({ribbn_dir}); pass ribbn_dir= or set $RIBBN_SCRIPTS_DIR")
    return Path(ribbn_dir)


def calib_dir(ribbn_dir=None):
    return ribbn_scripts_dir(ribbn_dir) / "src/ribbn_scripts/calibrations"

def _mac(s):
    return s.replace("_", ":")


# Hardware delay: the VNA measures Gamma at the switch, but the tag re-radiates at the antenna. The switch -> antenna
# path (round trip, per tag) moves the reference plane: Gamma_ant(f) = Gamma_meas(f) * exp(-j 2 pi f HW_DELAY_NS).
# 2.5 ns (firmware HW_DELAY_NS) takes the rfgen wall-sweep error median from +78 cm to +5 cm. Set 0 to disable.
HW_DELAY_NS = 2.5


def build_s11_cfg(vna_data, hw_delay_ns=HW_DELAY_NS):
    """cfg['s11'][mac][channel] = {'freq' Hz, 's11' complex 1 - Gamma_ant, 'phase' rad, 'amp' linear}.

    all_s11_poly.csv holds the raw VNA sweep (Polar Log/Phase): Gamma = 10**(dB/20) * exp(j*phase), moved to the
    antenna by hw_delay_ns; the stored load term is 1 - Gamma_ant, with phase / amp = np.angle / np.abs of it.
    """
    out = {}
    for _, r in vna_data.iterrows():
        freq = np.array(ast.literal_eval(r["Frequencies"]), dtype=float)
        phase_deg = np.array(ast.literal_eval(r["Phases"]), dtype=float)
        amp_db = np.array(ast.literal_eval(r["Amplituds"]), dtype=float)
        s11 = 10 ** (amp_db / 20) * np.exp(1j * np.deg2rad(phase_deg))   # complex S11 at the VNA plane (switch)
        s11 = s11 * np.exp(-1j * 2 * np.pi * freq * hw_delay_ns * 1e-9)   # reference plane moved to the antenna
        s11 = 1 - s11                                                        # load term 1 - Gamma
        out.setdefault(_mac(r["Tag MAC"]), {})[int(r["Channel"])] = {
            "freq": freq, "s11": s11, "phase": np.angle(s11), "amp": np.abs(s11)}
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


def load_hw_config(ribbn_dir=None, s11_path=None, pv_path=None, hw_delay_ns=HW_DELAY_NS, verbose=True):
    """{'s11': ..., 'pv': ...}, the cfg cal_theta_et_al takes."""
    s11_path = Path(s11_path) if s11_path else calib_dir(ribbn_dir) / S11_REL
    pv_path = Path(pv_path) if pv_path else calib_dir(ribbn_dir) / PV_REL
    cfg = {"s11": build_s11_cfg(pd.read_csv(s11_path), hw_delay_ns),
           "pv": build_pv_cfg(pd.read_csv(pv_path))}
    if verbose:
        print(f"S11 {s11_path.parent.parent.name}/{s11_path.name} (1 - S11, {hw_delay_ns} ns delay), PV {pv_path.parent.parent.name}")
    return cfg


def load_tag_mac_mapping(ribbn_dir=None, mac_tag_file=None):
    """{'Tag1': '98:A3:...', ...}; CSVs name tags, calibration is keyed by MAC."""
    mac_tag_file = mac_tag_file or ribbn_scripts_dir(ribbn_dir).parent / "mac-tag-mapping.json"
    with open(mac_tag_file) as f:
        return {v: k for k, v in json.load(f).items()}
