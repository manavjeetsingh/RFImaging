import os, glob, sys, ast, json
import numpy as np
import pandas as pd

# Usage: python linkFeatures_linPhaseCalc.py [root_dir] [out.csv]
#   Same as linkFeatures.py, except the per-direction phase, V and beta are NOT read from the saved
#   "Unidirectional Phase (deg)" / "Unidirectional V" / "Unidirectional beta" columns. They are
#   recomputed from the six saved channel voltages (Channel_{ch}_median) with the same least-squares
#   fit as BSTag-Firmware's phase_cal.cal_theta_et_al, but with the Tx tag's S11 taken from
#   all_s11_linear.csv (Amp_lin, linear |S11|) instead of all_s11_poly.csv (whose "Amplituds" column
#   holds |S11| in dB, which cal_theta_et_al used as if it were linear). The PV calibration
#   (all_pv_polynomials.csv) and the tag name -> MAC mapping are the ones collection.py uses.
#
#   Reads mpp_testing_multifeq_775-995*.csv from every subdirectory of root_dir, combines the two
#   unidirectional measurements of each tag pair into one link row (per frequency and run), and
#   attaches the tag-to-tag distance from that subdirectory's distances.csv (or points.csv) and the
#   tag positions (tagA_x/y/z, tagB_x/y/z) from its points.csv.
#
# Conventions follow SenSys'21 Eqs. 4.5-4.9. A row with Tx=A, Rx=B is A backscattering to B and
# yields the receiver-side estimates of that direction:
#   Theta_B = recomputed phase,  V_B = recomputed V,  beta_B = recomputed beta (= V_A*alpha)
# and the Tx=B, Rx=A row yields Theta_A, V_A, beta_A (= V_B*alpha). Then
#   theta_AB = ((Theta_A + Theta_B) / 2) mod pi        [rad]   (4.9)
#   theta_theoretical = (2*pi*f*d_AB / c) mod pi       [rad]   (d_AB in meters)
#   alpha_AB = 0.5 * (beta_A / V_B + beta_B / V_A)              (4.8)
#   avgV_A/avgV_B: mean of the raw "Voltages (mV)" trace recorded at that tag as Rx
#                  (V is used only for alpha)
#
# Recomputation per row (Rx <- Tx at frequency f), as in cal_theta_et_al:
#   amp_k = sqrt(uW_k * 50 * 2), uW_k from dBm_k = polyval(PV_poly[Rx][f], ln(Channel_k_median))
#   phi_k = interp(f, S11 freq, unwrap(S11 phase[Tx][k])),  a_k = interp(f, S11 freq, |S11|[Tx][k])
#   least squares  amp_k = V + x1*a_k*cos(phi_k) + x2*a_k*sin(phi_k)
#   theta = atan2(x2, x1),  beta = |(x1, x2)|
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "link_features_lin.csv")
PATTERN = "mpp_testing_multifeq_775-995*.csv"

FIRMWARE_DIR = "/home/manaj/BSTag-Firmware/data_collection"
CALIB_DIR = os.path.join(FIRMWARE_DIR, "ribbn_scripts/src/ribbn_scripts/calibrations")
VNA_DATA_PATH = os.path.join(CALIB_DIR, "VNA_data_Sept2026/processed", "all_s11_linear.csv")
VNA_AMP_COL = "Amp_lin"
PV_DATA_PATH = os.path.join(CALIB_DIR, "PV_data_Sept2026_705_995_-7/processed", "all_pv_polynomials.csv")
MAC_TAG_FILE = os.path.join(FIRMWARE_DIR, "mac-tag-mapping.json")

# Data tag name -> 1-based tag number used in distances.csv/points.csv (row index = number - 1).
ALIAS = {f"Tag{i}": i for i in range(1, 11)}
ALIAS.update({"Tag15": 11, "Tag16": 12, "Tag17": 13, "Tag18": 14, "Tag19": 15})

FREQ, RUN = "Frequency (MHz)", "Run Exp Num"
C = 299792458.0  # speed of light (m/s)


# ---------------------------------------------------------------------------
# Calibration (same structure as collection.load_hw_config)
# ---------------------------------------------------------------------------

def build_s11_cfg(vna_data, amp_col=VNA_AMP_COL):
    """cfg['s11'][mac][channel] = {'freq' (Hz), 'phase' (rad), 'amp'} from the VNA CSV."""
    s11_cfg = {}
    for _, row in vna_data.iterrows():
        mac = row["Tag MAC"].replace("_", ":")
        s11_cfg.setdefault(mac, {})[int(row["Channel"])] = {
            "freq": np.array(ast.literal_eval(row["Frequencies"])),
            "phase": np.deg2rad(np.array(ast.literal_eval(row["Phases"]))),
            "amp": np.array(ast.literal_eval(row[amp_col])),
        }
    return s11_cfg


def build_pv_cfg(pv_data):
    """cfg['pv'][mac][freq (Hz)] = PV polynomial (dBm vs ln(mV))."""
    pv_cfg = {}
    for _, row in pv_data.iterrows():
        mac = row["Tag MAC"].replace("_", ":")
        pv_cfg.setdefault(mac, {})[float(row["Frequency"]) * 1e6] = np.array(ast.literal_eval(row["Polynomial"]))
    return pv_cfg


def load_hw_config(vna_data_path=VNA_DATA_PATH, amp_col=VNA_AMP_COL, pv_data_path=PV_DATA_PATH):
    return {"s11": build_s11_cfg(pd.read_csv(vna_data_path), amp_col),
            "pv": build_pv_cfg(pd.read_csv(pv_data_path))}


def load_tag_mac_mapping(mac_tag_file=MAC_TAG_FILE):
    """{'Tag1': '98:A3:...', ...} -- collection.py's tag_mac_mapping."""
    with open(mac_tag_file) as f:
        return {v: k for k, v in json.load(f).items()}


def recompute_phase(df, cfg, tag_mac):
    """Return (theta_deg, V, beta) arrays recomputed from df's Channel_{ch}_median columns."""
    channels = sorted(int(c.split("_")[1]) for c in df.columns if c.startswith("Channel_") and c.endswith("_median"))
    medians = df[[f"Channel_{ch}_median" for ch in channels]].to_numpy(float)
    theta, V, beta = np.full(len(df), np.nan), np.full(len(df), np.nan), np.full(len(df), np.nan)
    pinv_cache = {}
    for i, (rx, tx, f_mhz) in enumerate(zip(df.Rx, df.Tx, df[FREQ])):
        f = float(f_mhz) * 1e6
        rx_mac, tx_mac = tag_mac[rx], tag_mac[tx]
        key = (tx_mac, f)
        if key not in pinv_cache:
            h = []
            for ch in channels:
                s11 = cfg["s11"][tx_mac][ch]
                p = np.interp(f, s11["freq"], np.unwrap(s11["phase"]))
                a = np.interp(f, s11["freq"], s11["amp"])
                h.append([1, a * np.cos(p), a * np.sin(p)])
            h = np.array(h)
            pinv_cache[key] = np.linalg.inv(h.T @ h) @ h.T
        with np.errstate(divide="ignore", invalid="ignore"):
            dbm = np.polyval(cfg["pv"][rx_mac][f], np.log(medians[i]))
        amp = np.sqrt(np.power(10, (dbm - 30) / 10) * 1e6 * 50 * 2)
        out = pinv_cache[key] @ amp
        theta[i] = np.rad2deg(np.arctan2(out[2], out[1]))
        V[i] = out[0]
        beta[i] = np.hypot(out[1], out[2])
    return theta, V, beta


# ---------------------------------------------------------------------------
# Link features (as in linkFeatures.py)
# ---------------------------------------------------------------------------

def load_distances(d):
    """Return an NxN tag distance matrix (index 0 = tag 1) for subdirectory d."""
    print(d)
    dist_path, pts_path = os.path.join(d, "distances.csv"), os.path.join(d, "points.csv")
    if os.path.exists(dist_path):
        return np.loadtxt(dist_path, delimiter=",", ndmin=2)
    if os.path.exists(pts_path):
        pts = pd.read_csv(pts_path)[["x", "y", "z"]].to_numpy()
        return np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    raise FileNotFoundError(f"no distances.csv or points.csv in {d}")


def load_points(d):
    """Return an Nx3 tag position array (index 0 = tag 1) from subdirectory d's points.csv."""
    return pd.read_csv(os.path.join(d, "points.csv"))[["x", "y", "z"]].to_numpy()


def trace_mean(s):
    return np.fromstring(s.strip("[]"), sep=",").mean()


def process(csv_path, cfg, tag_mac):
    d = os.path.dirname(csv_path)
    D = load_distances(d)
    P = load_points(d)
    df = pd.read_csv(csv_path)
    df["avgV"] = df["Voltages (mV)"].map(trace_mean)
    theta_deg, df["V"], df["beta"] = recompute_phase(df, cfg, tag_mac)
    df["th"] = np.deg2rad(theta_deg)
    keep = ["Tx", "Rx", FREQ, RUN, "th", "beta", "V", "avgV"]

    unknown = (set(df.Tx) | set(df.Rx)) - ALIAS.keys()
    if unknown:
        raise KeyError(f"{csv_path}: tags missing from ALIAS: {sorted(unknown)}")

    # Pair every A->B row with its B->A row; keep each unordered link once (A < B by alias number).
    fwd = df[keep].rename(columns={"Tx": "A", "Rx": "B", "th": "Theta_B", "beta": "beta_B",
                                   "V": "V_B", "avgV": "avgV_B"})
    rev = df[keep].rename(columns={"Tx": "B", "Rx": "A", "th": "Theta_A", "beta": "beta_A",
                                   "V": "V_A", "avgV": "avgV_A"})
    fwd = fwd[fwd.A.map(ALIAS) < fwd.B.map(ALIAS)]
    links = fwd.merge(rev, on=["A", "B", FREQ, RUN], how="inner")

    links["theta"] = np.mod((links.Theta_A + links.Theta_B) / 2, np.pi)
    links["alpha"] = 0.5 * (links.beta_A / links.V_B + links.beta_B / links.V_A)
    ia, ib = links.A.map(ALIAS).to_numpy() - 1, links.B.map(ALIAS).to_numpy() - 1
    links["distance"] = D[ia, ib]
    links["theta_theoretical"] = np.mod(2 * np.pi * links[FREQ] * 1e6 * links.distance / C, np.pi)
    links.insert(0, "experiment", os.path.basename(d))
    links["tagA_num"], links["tagB_num"] = ia + 1, ib + 1
    pos_cols = []
    for tag, idx in (("tagA", ia), ("tagB", ib)):
        for k, axis in enumerate("xyz"):
            links[f"{tag}_{axis}"] = P[idx, k]
            pos_cols.append(f"{tag}_{axis}")

    cols = ["experiment", "A", "B", "tagA_num", "tagB_num", FREQ, RUN, "theta", "theta_theoretical", "alpha",
            "avgV_A", "avgV_B", "V_A", "V_B", "Theta_A", "Theta_B", "beta_A", "beta_B", "distance"] + pos_cols
    return links[cols].rename(columns={"A": "tagA", "B": "tagB"})


if __name__ == "__main__":
    cfg = load_hw_config()
    tag_mac = load_tag_mac_mapping()
    files = sorted(glob.glob(os.path.join(ROOT, "*", PATTERN)))
    files = [f for f in files if f.endswith(".csv")]
    out = pd.concat([process(f, cfg, tag_mac) for f in files], ignore_index=True)
    # Link-wise: per experiment, each link's rows are contiguous, runs in order, frequencies within a run.
    out["experiment"] = out["experiment"].astype(int)
    out = out.sort_values(["experiment", "tagA_num", "tagB_num", RUN, FREQ], ignore_index=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"{len(files)} files -> {len(out)} link rows saved to {OUT_PATH}")
