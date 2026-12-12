"""Theta / attenuation calc: ribbn_scripts/processing/phase_cal.py (cal_theta_et_al) with 1 - S11, plus bidirectional."""
import math

import numpy as np
import pandas as pd

PERCENTILE = 70.0   # bladeRF default; rfgen CSVs record 30 in 'Aggregation Percentile'


def channel_levels(samples, q=PERCENTILE):
    """{ch: q-th percentile mV} of each channel's samples -> the adcs cal_theta_et_al takes."""
    return {ch: float(np.percentile(v, q)) for ch, v in samples.items()}


def cal_theta_et_al(adcs, rxName, txName, cfg, freq):
    """ribbn_scripts phase_cal.cal_theta_et_al; cfg['s11'] already holds the load term 1 - S11. freq in Hz.

    Fit per channel k: amp_k = V + beta |1 - G_k| cos(theta - angle(1 - G_k)), h rows [1, a cos p, a sin p].
    """
    amp = []
    phi = []
    attn = []
    for channel in adcs.keys():
        dbm = np.polyval(cfg['pv'][rxName][freq]['polynomial'], np.log(adcs[channel]))
        uW = np.power(10, (dbm - 30) / 10) * 1e6
        amp.append(np.sqrt(uW * 50 * 2))

        s11 = cfg['s11'][txName][channel]   # holds 1 - Gamma_ant (calibration_loading.build_s11_cfg)
        phi.append(np.interp(freq, s11['freq'], np.unwrap(s11['phase'])))
        attn.append(np.interp(freq, s11['freq'], s11['amp']))

    h = []
    for a, p in zip(attn, phi):
        h.append([1, a * np.cos(p), a * np.sin(p)])
    out = np.matmul(np.matmul(np.linalg.inv(np.matmul(np.transpose(h), h)), np.transpose(h)), amp)
    theta_deg = np.rad2deg(math.atan2(out[2], out[1]))
    V = out[0]
    beta = math.sqrt(out[1] * out[1] + out[2] * out[2])

    return theta_deg, V, beta


def unidirectional(df, cfg, tag_mac, q=None):
    """Add theta_deg / V / beta per row of data_load's frame; q=None uses each row's 'percentile'."""
    rows = []
    for _, r in df.iterrows():
        adcs = channel_levels(r["samples"], r["percentile"] if q is None else q)
        rows.append(cal_theta_et_al(adcs, tag_mac[r["Rx"]], tag_mac[r["Tx"]], cfg, r["freq_mhz"] * 1e6))
    out = df.copy()
    out[["theta_deg", "V", "beta"]] = np.array(rows)
    return out


def bidirectional_theta(theta_ab_deg, theta_ba_deg):
    """THETA = ((theta_ab + theta_ba)/2) mod pi, rad."""
    return ((np.deg2rad(theta_ab_deg) + np.deg2rad(theta_ba_deg)) / 2) % np.pi


def bidirectional_attn(beta_ab, V_ab, beta_ba, V_ba):
    """alpha = mean(beta_ab / V_ba, beta_ba / V_ab); beta_xy/V_xy from the row with Rx=x, Tx=y."""
    return 0.5 * (beta_ab / V_ba + beta_ba / V_ab)


def bidirectional(df, keys=("file", "freq_mhz", "run", "rep")):
    """Pair Rx=a/Tx=b with Rx=b/Tx=a rows (a < b by tag number) -> THETA (rad), alpha."""
    num = lambda s: s.str.extract(r"(\d+)$", expand=False).astype(int)
    keys = [k for k in keys if k in df.columns]
    d = df[["Rx", "Tx", *keys, "theta_deg", "V", "beta"]]
    fwd, rev = d[num(d["Rx"]) < num(d["Tx"])], d[num(d["Rx"]) > num(d["Tx"])]
    m = fwd.merge(rev, left_on=["Rx", "Tx", *keys], right_on=["Tx", "Rx", *keys],
                  suffixes=("_a", "_b"), validate="one_to_one")
    m["THETA"] = bidirectional_theta(m["theta_deg_a"], m["theta_deg_b"])
    m["alpha"] = bidirectional_attn(m["beta_a"], m["V_a"], m["beta_b"], m["V_b"])
    m = m.rename(columns={"Rx_a": "T1", "Tx_a": "T2"})
    extra = [c for c in ("source", "wall_cm") if c in df.columns]
    if extra:   # carry per-file metadata back on
        m = m.merge(df[["file", *extra]].drop_duplicates("file"), on="file") if "file" in keys else m
    return m[["T1", "T2", *keys, *[c for c in extra if c in m.columns], "THETA", "alpha"]]
