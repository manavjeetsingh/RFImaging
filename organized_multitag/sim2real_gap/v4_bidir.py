"""v4 bidirectional table (same format as cache/gap_real_improvedv3.pkl): blind state calibration + v3 transform."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/home/manaj/RFImaging/organized_multitag/roomsweeps_processing")
from roomsweeps_wall_distance import bidirectional
C = Path(__file__).resolve().parent / "cache"
DELAY_NS, ALPHA_RATIO = 2.65, 0.481
u = pd.read_pickle(C / "v4_uni.pkl").dropna(subset=["Unidirectional Phase (deg)"])
u["Unidirectional Phase (deg)"] = (u["Unidirectional Phase (deg)"] - 360 * u["Frequency (MHz)"] * DELAY_NS * 1e-3 + 180) % 360 - 180
u["Unidirectional beta"] = u["Unidirectional beta"] / ALPHA_RATIO
ref = pd.read_pickle(C / "gap_real_improvedv3.pkl")
lab = ref.drop_duplicates(["exp", "T1", "T2"])[["exp", "T1", "T2", "lab1", "lab2"]]
out = []
for e, g in u.groupby("exp"):
    out.append(bidirectional(g.drop(columns=["exp", "theta_v2", "beta_v2"])).assign(exp=e))
b = pd.concat(out, ignore_index=True).merge(lab, on=["exp", "T1", "T2"], how="inner")
b.to_pickle(C / "gap_real_v4.pkl"); print(b.shape, ref.shape)
