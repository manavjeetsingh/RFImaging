import numpy as np, pandas as pd, open3d as o3d, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/home/manaj/RFImaging/organized_multitag/roomscans/"
v = np.asarray(o3d.io.read_triangle_mesh(D + "merged.ply").vertices)
m = pd.read_csv(D + "merged_markers.csv")
fig, axs = plt.subplots(1, 3, figsize=(21, 7))
for ax, (lo, hi) in zip(axs, [(0.15, 0.6), (0.6, 1.2), (1.2, 2.0)]):
    s = v[(v[:, 2] > lo) & (v[:, 2] < hi)]
    ax.hist2d(s[:, 0], s[:, 1], bins=300, cmap="Greys", vmax=np.percentile(np.histogram2d(s[:,0], s[:,1], 300)[0], 99))
    ax.scatter(m.x, m.y, s=6, c="r")
    for i in (1, 8, 129, 136): r = m[m["index"] == i]; ax.text(r.x.iloc[0], r.y.iloc[0], str(i), color="b")
    ax.set_title(f"scan points z {lo}-{hi} m"); ax.set_aspect("equal")
plt.tight_layout(); plt.savefig("' + str(__import__('pathlib').Path(__file__).resolve().parent / 'cache' / 'scan_map.png') + '", dpi=70)
print(v[:, 2].min(), v[:, 2].max(), len(v))
