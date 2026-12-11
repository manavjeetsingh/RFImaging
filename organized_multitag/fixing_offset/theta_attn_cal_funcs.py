"""Theta / attenuation calc, split out of ribbn_scripts/processing/phase_cal.py (cal_theta_et_al)."""
import numpy as np
import pandas as pd

PERCENTILE = 70.0   # bladeRF default; rfgen CSVs record 30 in 'Aggregation Percentile'


def channel_levels(samples, q=PERCENTILE):
    """{ch: q-th percentile mV} of each channel's samples -> the adcs cal_theta_et_al takes."""
    return {ch: float(np.percentile(v, q)) for ch, v in samples.items()}


def pv_to_dbm(adc_mv, pv_poly):
    return np.polyval(pv_poly, np.log(adc_mv))   # PV poly: ln(mV) -> dBm


def dbm_to_amp(dbm):
    uW = np.power(10, (dbm - 30) / 10) * 1e6
    return np.sqrt(uW * 50 * 2)   # peak amplitude into 50 ohm


def pv_amp(adc_mv, rx_mac, cfg, freq):
    return dbm_to_amp(pv_to_dbm(adc_mv, cfg["pv"][rx_mac][freq]["polynomial"]))


def s11_at(tx_mac, channel, cfg, freq):
    """(phi rad, attn linear) of the Tx tag's channel load at freq (Hz)."""
    s11 = cfg["s11"][tx_mac][channel]
    phi = np.interp(freq, s11["freq"], np.unwrap(s11["phase"]))
    attn = np.interp(freq, s11["freq"], s11["amp"])
    return phi, attn


def design_matrix(attn, phi):
    attn, phi = np.asarray(attn), np.asarray(phi)
    return np.column_stack([np.ones_like(attn), 1-attn * np.cos(phi), attn * np.sin(phi)])   # rows [1, a cos p, a sin p]


def lstsq_fit(h, amp):
    return np.linalg.inv(h.T @ h) @ h.T @ np.asarray(amp)   # normal equations, as phase_cal.py


def unpack_fit(out):
    """(theta_deg, V, beta) from fit [V, beta cos theta, beta sin theta]."""
    return np.rad2deg(np.arctan2(out[2], out[1])), out[0], np.hypot(out[1], out[2])


def cal_theta_et_al(adcs, rx_mac, tx_mac, cfg, freq):
    """phase_cal.cal_theta_et_al: adcs {ch: mV}, MACs, freq Hz -> (theta_deg, V, beta)."""
    chans = list(adcs.keys())
    amp = [pv_amp(adcs[ch], rx_mac, cfg, freq) for ch in chans]
    phi, attn = zip(*(s11_at(tx_mac, ch, cfg, freq) for ch in chans))
    return unpack_fit(lstsq_fit(design_matrix(attn, phi), amp))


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
