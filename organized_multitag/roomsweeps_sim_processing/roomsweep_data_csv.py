"""Add the room-sweep columns to grid_link_dataset.py's output, matching roomsweeps_simulated_data/data.csv:
T1/T2 as tag numbers (grid_link_dataset gives position indices), exp, source, L1/L2 (floor labels, −1 off the real
grid), col1/row1/col2/row2 (grid coordinates).

    python roomsweep_data_csv.py <sim_dir> <grid_link_dataset csv> [out csv, default <sim_dir>/data.csv]
"""
import pickle
import sys

import pandas as pd

sim_dir, raw = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else f"{sim_dir}/data.csv"
df = pd.read_csv(raw)
with open(f"{sim_dir}/run_config.pkl", "rb") as f:
    cfg = pickle.load(f)
parts = []
for e, g in df.groupby("sim_idx", sort=True):
    with open(f"{sim_dir}/sim_{e:05d}.pkl", "rb") as f:
        sim = pickle.load(f)
    tn, lab, cr = sim["tag_numbers"], sim["labels"], sim["col_row"]
    i1, i2 = g["T1"].to_numpy(), g["T2"].to_numpy()
    g = g.assign(T1=tn[i1], T2=tn[i2], L1=lab[i1], L2=lab[i2],
                 col1=cr[i1, 0], row1=cr[i1, 1], col2=cr[i2, 0], row2=cr[i2, 1])
    g.insert(2, "exp", sim["exp"])
    g.insert(3, "source", cfg["EXP_SOURCE"][sim["exp"]])
    parts.append(g)
pd.concat(parts, ignore_index=True).to_csv(out, index=False)
print(f"{out}: {sum(map(len, parts))} rows")
