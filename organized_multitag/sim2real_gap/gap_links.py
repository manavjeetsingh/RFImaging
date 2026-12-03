"""Paired real (v3) / sim (v2, exc0) link table: per link and frequency, real runs + sim value.
Saves gap_links.pkl: DataFrame exp,T1,T2,d_cm,lab1,lab2,freq,run,theta_r,alpha_r and sim table."""
import sys
import numpy as np
import pandas as pd

ROOT = "/home/manaj/RFImaging/organized_multitag"
sys.path.insert(0, ROOT + "/roomsweeps_sim_processing")
import roomsweeps_sim_common as S
import roomsweeps_wall_distance as R

R.set_data_version(sys.argv[1] if len(sys.argv) > 1 else "improvedv3")
S.set_data_version("improvedv2")
OUT = str(__import__('pathlib').Path(__file__).resolve().parent / 'cache') + '/'

real_pos, sim_pos = R.all_positions(), S.all_positions()
reals, sims = [], []
for exp in [str(e) for e in range(1, 18)]:
    if not (exp in real_pos and R.has_experiment(exp) and exp in sim_pos and S.has_experiment(exp)):
        print("skip", exp); continue
    rb = R.load_bidir(exp).assign(exp=exp)
    sb = S.load_bidir(exp, "runs").assign(exp=exp)
    for b, pos in ((rb, real_pos[exp]), (sb, sim_pos[exp])):
        lab = pos["label"]
        b["lab1"] = b["T1"].map(lab); b["lab2"] = b["T2"].map(lab)
    reals.append(rb); sims.append(sb)
real = pd.concat(reals, ignore_index=True).dropna(subset=["lab1", "lab2"])
sim = pd.concat(sims, ignore_index=True).dropna(subset=["lab1", "lab2"])
print(real.shape, sim.shape, real.run.nunique(), sim.run.nunique())
real.to_pickle(OUT + f"gap_real_{R.DATA_VERSION}.pkl"); sim.to_pickle(OUT + "gap_sim_v2.pkl")
print(real.head()); print(sim.head())
