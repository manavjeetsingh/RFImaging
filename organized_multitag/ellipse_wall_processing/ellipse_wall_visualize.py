"""Visual check of the ellipse / one-wall simulation (T2TSionnaSim/datagen_realistic/ellipseTagDatagen_oneWall.py).

Two tags, d apart, are the foci of an ellipse whose tangent is the wall; each ellipse (d, Δ = 2a − d) is posed so the
wall is the tangent at K points equally spaced in arc length around its perimeter, with the tangent point fixed on
the wall. Two runs with identical geometry and exciters:

  ../ellipse_wall_simulated_data                  Sionna max_depth 5 (the wall reflects)
  ../ellipse_wall_simulated_data_noreflection     max_depth 0 (line of sight only)

Figures (ellipse_wall_visualize_out/):
  fig1_geometry_poses.png     one ellipse: every pose's ellipse, tags, the tangent point and the wall-bounce rays
  fig2_geometry_grid.png      the poses of 3 distances × 3 sizes
  fig3_geometry_checks.png    |Tag1 Tag2| = d, wall-bounce path = 2a, incidence angle vs pose, tag–wall distances
  fig4_channel_vs_pose.png    tag-to-tag channel h_link vs pose at one frequency: wall vs no reflection, and the
                              wall echo relative to line of sight, (h_wall − h_LOS) / h_LOS
  fig5_phase_vs_freq.png      link phase and Θ = (θ12 + θ21)/2 mod π (exciter 0) vs frequency
  fig6_summary_maps.png       per ellipse (d × Δ): echo strength and how much the wall moves the phase
  summary.txt                 the numeric checks

Usage:  python ellipse_wall_visualize.py [--wall-dir DIR] [--free-dir DIR] [--d 1.0] [--delta 0.9] [--freq-mhz 915]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
C0 = 299792458.0

# reference palette (dataviz skill): categorical slots 1, 2; text / grid inks
WALL_C, FREE_C = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
WALL_FILL = "#9a9a9a"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False})


def grid(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def load(run_dir):
    run_dir = Path(run_dir)
    cfg = pd.read_pickle(run_dir / "run_config.pkl")
    links = pd.read_csv(run_dir / "links.csv")
    chan = pd.read_csv(run_dir / "link_channels.csv")
    chan["h"] = chan["h_amp"] * np.exp(1j * np.deg2rad(chan["h_phase_deg"]))
    meas = pd.read_csv(run_dir / "measurements.csv")
    return cfg, links, chan, meas


def nearest(values, x):
    values = np.unique(values)
    return float(values[np.argmin(np.abs(values - x))])


def pick_ellipse(links, d, delta):
    d, delta = nearest(links["d_m"], d), nearest(links["excess_path_m"], delta)
    return links[np.isclose(links["d_m"], d) & np.isclose(links["excess_path_m"], delta)].sort_values("pose")


def ellipse_outline(row, n=200):
    """World xy of the posed ellipse of one links.csv row (rotation from the foci, centre = midpoint)."""
    t1, t2 = np.array([row.tag1_x, row.tag1_y]), np.array([row.tag2_x, row.tag2_y])
    u = (t2 - t1) / np.linalg.norm(t2 - t1)
    v = np.array([-u[1], u[0]])
    s = np.linspace(0, 2 * np.pi, n)
    return (t1 + t2) / 2 + np.outer(row.a_m * np.cos(s), u) + np.outer(row.b_m * np.sin(s), v)


def draw_wall(ax, wall, x_lo, x_hi):
    ax.axhspan(wall["y_back"], wall["y_face"], color=WALL_FILL, alpha=0.6, lw=0)
    ax.text(x_hi, wall["y_face"] * 0.5 + wall["y_back"] * 0.5, " wall ", ha="right", va="center", fontsize=7,
            color=INK)
    ax.set_xlim(x_lo, x_hi)


def fig_poses(cfg, links, d, delta, out):
    L = pick_ellipse(links, d, delta)
    K = len(L)
    wall = cfg["WALL"]
    hi = [k for k in (0, K // 8, K // 4, 3 * K // 8) if k < K]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for _, r in L.iterrows():
        xy = ellipse_outline(r)
        strong = r.pose in hi
        ax.plot(xy[:, 0], xy[:, 1], color=WALL_C if strong else "#c4c4c4", lw=1.4 if strong else 0.6,
                zorder=3 if strong else 1)
    for _, r in L.iterrows():
        ax.plot([r.tag1_x, r.tag2_x], [r.tag1_y, r.tag2_y], color=INK2, lw=0.5, zorder=2)
    for k in hi:
        r = L[L["pose"] == k].iloc[0]
        ax.plot([r.tag1_x, r.tangent_x, r.tag2_x], [r.tag1_y, r.tangent_y, r.tag2_y], color=FREE_C, lw=1.2,
                ls="--", zorder=4)
        ax.annotate(f"k={k}", (r.tag2_x, r.tag2_y), textcoords="offset points", xytext=(6, 4), fontsize=8, color=INK)
    ax.scatter(L.tag1_x, L.tag1_y, s=30, marker="o", color=INK, zorder=5, label="Tag1 (focus −c)")
    ax.scatter(L.tag2_x, L.tag2_y, s=40, marker="^", facecolor="white", edgecolor=INK, zorder=5,
               label="Tag2 (focus +c)")
    ax.scatter([L.tangent_x.iloc[0]], [L.tangent_y.iloc[0]], s=70, marker="x", color=INK, zorder=6,
               label="wall tangent point (fixed)")
    ax.plot([], [], color=WALL_C, lw=1.4, label="ellipse of a highlighted pose")
    ax.plot([], [], color=FREE_C, lw=1.2, ls="--", label="wall bounce Tag1 → tangent → Tag2")
    span = L[["tag1_x", "tag2_x"]].to_numpy()
    pad = 0.3 + L.a_m.iloc[0] * 0.2
    draw_wall(ax, wall, min(span.min(), L.tangent_x.iloc[0]) - pad - L.a_m.iloc[0] * 0.5,
              max(span.max(), L.tangent_x.iloc[0]) + pad + L.a_m.iloc[0] * 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    grid(ax)
    r0 = L.iloc[0]
    ax.set_title(f"d = {r0.d_m * 100:.0f} cm, Δ = 2a − d = {r0.excess_path_m * 100:.0f} cm  (a = {r0.a_m:.3f} m, "
                 f"b = {r0.b_m:.3f} m)\n{K} poses, wall tangent every 1/{K} of the perimeter", color=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_grid(cfg, links, out):
    ds, xs = np.unique(links["d_m"]), np.unique(links["excess_path_m"])
    show_d = sorted({ds[0], ds[len(ds) // 2], ds[-1]})
    show_x = sorted({xs[0], xs[len(xs) // 2], xs[-1]})
    fig, axes = plt.subplots(len(show_d), len(show_x), figsize=(4.6 * len(show_x), 4.0 * len(show_d)), squeeze=False)
    for i, d in enumerate(show_d):
        for j, dx in enumerate(show_x):
            ax = axes[i, j]
            L = pick_ellipse(links, d, dx)
            for _, r in L.iterrows():
                xy = ellipse_outline(r)
                ax.plot(xy[:, 0], xy[:, 1], color="#c4c4c4", lw=0.5)
                ax.plot([r.tag1_x, r.tag2_x], [r.tag1_y, r.tag2_y], color=WALL_C, lw=1.0)
            ax.scatter(L.tag1_x, L.tag1_y, s=10, color=INK, zorder=3)
            ax.scatter(L.tag2_x, L.tag2_y, s=14, marker="^", facecolor="white", edgecolor=INK, zorder=3)
            ax.scatter([L.tangent_x.iloc[0]], [L.tangent_y.iloc[0]], marker="x", color=INK, zorder=4)
            ext = np.concatenate([ellipse_outline(r) for _, r in L.iterrows()])
            draw_wall(ax, cfg["WALL"], ext[:, 0].min() - 0.15, ext[:, 0].max() + 0.15)
            ax.set_ylim(cfg["WALL"]["y_back"] - 0.05, ext[:, 1].max() + 0.1)
            ax.set_aspect("equal")
            grid(ax)
            ax.set_title(f"d = {d * 100:.0f} cm, Δ = {dx * 100:.0f} cm (2a = {(d + dx) * 100:.0f} cm)", color=INK)
    fig.suptitle("Tag pairs (blue: Tag1 ● — Tag2 △) and their ellipses (grey), every pose; × = wall tangent point",
                 color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def geometry_residuals(links):
    t1, t2 = links[["tag1_x", "tag1_y"]].to_numpy(), links[["tag2_x", "tag2_y"]].to_numpy()
    p = links[["tangent_x", "tangent_y"]].to_numpy()
    sep = np.linalg.norm(t2 - t1, axis=1)
    bounce = np.linalg.norm(p - t1, axis=1) + np.linalg.norm(t2 - p, axis=1)
    wall_y = links["tangent_y"].to_numpy()
    # the bounce point is the specular one: mirror Tag2 in the wall, the line Tag1 → mirror crosses the wall at P
    m2 = np.column_stack([t2[:, 0], 2 * wall_y - t2[:, 1]])
    s = (wall_y - t1[:, 1]) / (m2[:, 1] - t1[:, 1])
    spec_x = t1[:, 0] + s * (m2[:, 0] - t1[:, 0])
    return {"sep_err": sep - links["d_m"], "bounce_err": bounce - links["reflected_path_m"],
            "spec_err": spec_x - p[:, 0], "b2_err": links["tag1_wall_m"] * links["tag2_wall_m"] - links["b_m"] ** 2}


def fig_checks(links, res, d, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    ax.scatter(links["d_m"] + links["excess_path_m"], links["reflected_path_m"] + res["bounce_err"], s=8,
               color=WALL_C, label="|Tag1 P| + |P Tag2|, every link")
    lim = [0, (links["d_m"] + links["excess_path_m"]).max() * 1.05]
    ax.plot(lim, lim, color=INK2, lw=1, ls="--", label="= 2a = d + Δ")
    ax.set_xlabel("d + Δ (m)")
    ax.set_ylabel("wall-bounce path through the tangent point P (m)")
    ax.set_title(f"bounce path = 2a (max err {np.abs(res['bounce_err']).max():.1e} m); "
                 f"P is the specular point (max err {np.abs(res['spec_err']).max():.1e} m)", fontsize=8.5)
    ax.legend()
    grid(ax)

    ax = axes[1]
    dd = nearest(links["d_m"], d)
    sub = links[np.isclose(links["d_m"], dd)]
    sizes = np.unique(sub["excess_path_m"])
    blues = plt.get_cmap("Blues")(np.linspace(0.35, 0.95, len(sizes)))
    for col, dx in zip(blues, sizes):
        s = sub[np.isclose(sub["excess_path_m"], dx)].sort_values("pose")
        ax.plot(s["pose"], s["incidence_deg"], marker="o", ms=3, lw=1.2, color=col, label=f"Δ = {dx * 100:.0f} cm")
    ax.set_xlabel("pose k (tangent point at arc fraction k / K)")
    ax.set_ylabel("incidence angle at the wall (deg)")
    ax.set_title(f"d = {dd * 100:.0f} cm: incidence angle around the ellipse")
    ax.legend(ncol=2)
    grid(ax)

    ax = axes[2]
    for col, dx in zip(blues, sizes):
        s = sub[np.isclose(sub["excess_path_m"], dx)].sort_values("pose")
        ax.plot(s["pose"], s["tag1_wall_m"], lw=1.2, color=col)
        ax.plot(s["pose"], s["tag2_wall_m"], lw=1.2, color=col, ls="--")
    ax.plot([], [], color=INK2, label="Tag1")
    ax.plot([], [], color=INK2, ls="--", label="Tag2")
    ax.set_xlabel("pose k")
    ax.set_ylabel("tag distance from the wall face (m)")
    ax.set_title(f"d = {dd * 100:.0f} cm: tag–wall distances (Tag1 · Tag2 = b², "
                 f"max err {np.abs(res['b2_err']).max():.1e} m²)", fontsize=9)
    ax.legend()
    grid(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_channel_vs_pose(links, chan_w, chan_f, d, freq, out):
    dd = nearest(links["d_m"], d)
    fq = nearest(chan_w["freq_mhz"], freq)
    sizes = np.unique(links["excess_path_m"])
    show = sorted({sizes[0], sizes[len(sizes) // 2], sizes[-1]})
    fig, axes = plt.subplots(4, len(show), figsize=(4.8 * len(show), 11), squeeze=False, sharex=True)
    for j, dx in enumerate(show):
        L = pick_ellipse(links, dd, dx)
        cw = chan_w[(chan_w["freq_mhz"] == fq) & chan_w["link"].isin(L["link"])].set_index("pose").sort_index()
        cf = chan_f[(chan_f["freq_mhz"] == fq) & chan_f["link"].isin(L["link"])].set_index("pose").sort_index()
        k = cw.index.to_numpy()
        echo = (cw["h"] - cf["h"]) / cf["h"]
        a = axes[0, j]
        a.plot(k, 20 * np.log10(cw["h_amp"]), color=WALL_C, marker="o", ms=3, label="wall (max_depth 5)")
        a.plot(k, 20 * np.log10(cf["h_amp"]), color=FREE_C, marker="s", ms=3, label="no reflection (max_depth 0)")
        a.set_ylabel("|h_link| (dB)")
        a.set_title(f"d = {dd * 100:.0f} cm, Δ = {dx * 100:.0f} cm, {fq:.0f} MHz", color=INK)
        a = axes[1, j]
        a.plot(k, cw["h_phase_deg"], color=WALL_C, marker="o", ms=3)
        a.plot(k, cf["h_phase_deg"], color=FREE_C, marker="s", ms=3)
        a.set_ylabel("∠h_link (deg)")
        a = axes[2, j]
        a.plot(k, np.abs(echo), color=WALL_C, marker="o", ms=3)
        a.set_ylabel("|wall echo / LOS|")
        a.set_ylim(bottom=0)
        a = axes[3, j]
        a.plot(k, np.rad2deg(np.angle(echo)), color=WALL_C, marker="o", ms=3)
        exp = np.rad2deg(np.angle(np.exp(-2j * np.pi * fq * 1e6 * dx / C0) * -1))
        a.axhline(exp, color=INK2, ls="--", lw=1, label="−2πfΔ/c + 180° (ideal mirror)")
        a.set_ylabel("∠(wall echo / LOS) (deg)")
        a.set_xlabel("pose k")
        a.set_ylim(-180, 180)
        a.legend(loc="lower right")
        for a in axes[:, j]:
            grid(a)
    axes[0, 0].legend(loc="lower left")
    fig.suptitle("Tag-to-tag channel around one ellipse: direct path d and bounce path 2a are the same in every pose, so "
                 "only the wall's incidence-angle response changes", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_phase_vs_freq(links, chan_w, chan_f, meas_w, meas_f, d, delta, out):
    L = pick_ellipse(links, d, delta)
    K = len(L)
    poses = [k for k in (0, K // 8, K // 4, 3 * K // 8, K // 2) if k < K]
    fig, axes = plt.subplots(2, len(poses), figsize=(3.9 * len(poses), 7.5), squeeze=False, sharey="row")
    for j, k in enumerate(poses):
        link = int(L[L["pose"] == k]["link"].iloc[0])
        r = L[L["pose"] == k].iloc[0]
        for chan, col, mk, lab in ((chan_w, WALL_C, "o", "wall"), (chan_f, FREE_C, "s", "no reflection")):
            c = chan[chan["link"] == link].sort_values("freq_mhz")
            axes[0, j].plot(c["freq_mhz"], np.rad2deg(np.unwrap(np.deg2rad(c["h_phase_deg"]))), color=col,
                            marker=mk, ms=3, label=lab)
        for meas, col, mk, lab in ((meas_w, WALL_C, "o", "wall"), (meas_f, FREE_C, "s", "no reflection")):
            m = meas[(meas["link"] == link) & (meas["exciter"] == 0)]
            t12 = m[m["Rx"] == "Tag1"].set_index("freq_mhz").sort_index()["phase_deg"]
            t21 = m[m["Rx"] == "Tag2"].set_index("freq_mhz").sort_index()["phase_deg"]
            big_theta = np.rad2deg(((np.deg2rad(t12) + np.deg2rad(t21)) / 2) % np.pi)   # Θ = (θ12 + θ21)/2 mod π
            x, y = big_theta.index.to_numpy(float), big_theta.to_numpy()
            jump = np.flatnonzero(np.abs(np.diff(y)) > 90)                               # break the line at wraps
            axes[1, j].plot(np.insert(x, jump + 1, np.nan), np.insert(y, jump + 1, np.nan), color=col, marker=mk,
                            ms=3, label=lab)
            axes[1, j].set_ylim(0, 180)
            axes[1, j].set_yticks([0, 45, 90, 135, 180])
        axes[0, j].set_title(f"pose {k}: incidence {r.incidence_deg:.0f}°, link at {r.link_angle_deg:.0f}° to wall\n"
                             f"Tag1 {r.tag1_wall_m:.2f} m, Tag2 {r.tag2_wall_m:.2f} m from wall", fontsize=8.5)
        axes[1, j].set_xlabel("frequency (MHz)")
        for a in axes[:, j]:
            grid(a)
    axes[0, 0].set_ylabel("∠h_link, unwrapped (deg)")
    axes[1, 0].set_ylabel("Θ = (θ12 + θ21)/2 mod π, exciter 0 (deg)")
    axes[0, 0].legend()
    r0 = L.iloc[0]
    fig.suptitle(f"d = {r0.d_m * 100:.0f} cm, Δ = {r0.excess_path_m * 100:.0f} cm: top = tag-to-tag channel only, "
                 f"bottom = estimator output Θ = (θ12 + θ21)/2 mod π (VNA S11 of both tags, exciter terms included)", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_maps(links, chan_w, chan_f, freq, out):
    fq = nearest(chan_w["freq_mhz"], freq)
    cw = chan_w[chan_w["freq_mhz"] == fq].set_index("link")
    cf = chan_f[chan_f["freq_mhz"] == fq].set_index("link")
    L = links.set_index("link")
    echo = (cw["h"] - cf["h"]) / cf["h"]
    dphi = np.rad2deg(np.angle(cw["h"] / cf["h"]))
    df = pd.DataFrame({"d": L["d_m"], "dx": L["excess_path_m"], "echo": np.abs(echo), "dphi": dphi})
    g = df.groupby(["d", "dx"])
    maps = {"mean |wall echo / LOS| over poses": g["echo"].mean().unstack(),
            "wall phase shift ∠(h_wall / h_LOS): max − min over poses (deg)": g["dphi"].agg(lambda x: x.max() - x.min()).unstack(),
            "wall phase shift: mean |∠(h_wall / h_LOS)| (deg)": g["dphi"].agg(lambda x: np.abs(x).mean()).unstack()}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (title, M) in zip(axes, maps.items()):
        im = ax.imshow(M.T.to_numpy(), origin="lower", aspect="auto", cmap="Blues",
                       extent=[-0.5, len(M.index) - 0.5, -0.5, len(M.columns) - 0.5])
        ax.set_xticks(range(len(M.index)), [f"{v * 100:.0f}" for v in M.index], rotation=90)
        ax.set_yticks(range(len(M.columns)), [f"{v * 100:.0f}" for v in M.columns])
        ax.set_xlabel("tag distance d (cm)")
        ax.set_ylabel("ellipse size Δ = 2a − d (cm)")
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"Per ellipse at {fq:.0f} MHz", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wall-dir", default=ROOT / "ellipse_wall_simulated_data")
    ap.add_argument("--free-dir", default=ROOT / "ellipse_wall_simulated_data_noreflection")
    ap.add_argument("--out", default=HERE / "ellipse_wall_visualize_out")
    ap.add_argument("--d", type=float, default=1.0, help="tag distance of the single-ellipse figures [m]")
    ap.add_argument("--delta", type=float, default=0.9, help="excess path Δ of the single-ellipse figures [m]")
    ap.add_argument("--freq-mhz", type=float, default=915)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg, links, chan_w, meas_w = load(args.wall_dir)
    cfg_f, links_f, chan_f, meas_f = load(args.free_dir)
    cols = ["tag1_x", "tag1_y", "tag2_x", "tag2_y"]
    same_geom = links[cols].equals(links_f[cols])
    lines = [f"wall run:          {Path(args.wall_dir).resolve()}  (max_depth {cfg['MAX_DEPTH']})",
             f"no-reflection run: {Path(args.free_dir).resolve()}  (max_depth {cfg_f['MAX_DEPTH']})",
             f"identical tag positions in both runs: {same_geom}",
             f"{links['ellipse'].nunique()} ellipses × {cfg['N_TANGENT']} poses = {len(links)} links; "
             f"d {links['d_m'].min():.2f}…{links['d_m'].max():.2f} m; Δ {sorted(links['excess_path_m'].unique())}",
             f"Tag1 VNA cal {cfg['TAG_CAL']['Tag1']} ({cfg['CAL_MACS'][cfg['TAG_CAL']['Tag1']]}), "
             f"Tag2 VNA cal {cfg['TAG_CAL']['Tag2']} ({cfg['CAL_MACS'][cfg['TAG_CAL']['Tag2']]}), "
             f"estimator {cfg['ESTIMATOR']}, {len(cfg['FREQ_RANGE_HZ'])} freqs"]
    res = geometry_residuals(links)
    lines += [f"max |tag separation − d|           = {np.abs(res['sep_err']).max():.2e} m",
              f"max |bounce path via P − 2a|       = {np.abs(res['bounce_err']).max():.2e} m",
              f"max |specular point x − tangent x| = {np.abs(res['spec_err']).max():.2e} m",
              f"max |d1·d2 − b²|                   = {np.abs(res['b2_err']).max():.2e} m²",
              f"tag–wall distance range            = {links[['tag1_wall_m', 'tag2_wall_m']].min().min():.3f} … "
              f"{links[['tag1_wall_m', 'tag2_wall_m']].max().max():.3f} m"]
    # no-reflection run: h_link must be the free-space LOS term, exp(−j2πfd/c), the same for every pose of a distance
    cf = chan_f.merge(links[["link", "d_m"]], on="link")
    los_err = np.angle(cf["h"] * np.exp(2j * np.pi * cf["freq_mhz"] * 1e6 * cf["d_m"] / C0), deg=True)
    amp_spread = cf.groupby(["d_m", "freq_mhz"])["h_amp"].agg(lambda x: x.max() / x.min() - 1).max()
    lines += [f"no-reflection run: max |∠h_link + 2πfd/c| = {np.abs(los_err).max():.3f} deg, "
              f"max relative |h_link| spread across poses of one d = {amp_spread:.2e}"]
    summary = "\n".join(lines)
    print(summary)
    (out / "summary.txt").write_text(summary + "\n")

    fig_poses(cfg, links, args.d, args.delta, out / "fig1_geometry_poses.png")
    fig_grid(cfg, links, out / "fig2_geometry_grid.png")
    fig_checks(links, res, args.d, out / "fig3_geometry_checks.png")
    fig_channel_vs_pose(links, chan_w, chan_f, args.d, args.freq_mhz, out / "fig4_channel_vs_pose.png")
    fig_phase_vs_freq(links, chan_w, chan_f, meas_w, meas_f, args.d, args.delta, out / "fig5_phase_vs_freq.png")
    fig_maps(links, chan_w, chan_f, args.freq_mhz, out / "fig6_summary_maps.png")
    print(f"figures → {out}")


if __name__ == "__main__":
    main()
