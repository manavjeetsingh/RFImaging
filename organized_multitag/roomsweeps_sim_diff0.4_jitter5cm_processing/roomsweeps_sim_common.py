"""Data layer of the simulated room sweeps (../roomsweeps_simulated_data_diffuse0.4_jitter5cm, from
T2TSionnaSim/datagen_realistic/roomsweepTagDatagen.py): the simulated stand-ins for the real-data helpers in
roomsweeps_processing/roomsweeps_wall_distance.py, shared by every script in roomsweeps_sim_diff0.4_jitter5cm_processing/.

- Grid points: the real floor labels 1–136 keep their numbers (17 columns × 8 rows, col = (n-1)//8, row = (n-1)%8);
  points of the extended grid (col < 0: beyond column 0 towards the x_max wall; row >= 8: beyond row 8) get ids
  EXT_BASE + k. label_grid / point_id convert both ways, so a "label" is a unique grid-point id everywhere.
- Coordinates: ExpRoom metres, column 0 → 16 along −x, row 1 → 8 along +y, true tile TILE_M = 45.72 cm. TILE_CM = 46
  is the nominal length unit the real scripts use for link lengths and spans.
- markers: DataFrame indexed by grid-point id with x, y (the real scripts' merged_markers.csv equivalent).
- Walls: ExpRoom's four wall faces with the real names (Edge02 = x_max, Edge01 = x_min, Row-1 = y_min, Row-8 = y_max).
- θ̂, α̂: load_bidir reads the real-format CSV(s) the generator writes and runs the real script's bidirectional();
  exciter k is one run, "runs" makes the exciters runs 0, 1, 2.
- data version (set_data_version / add_data_version_arg, like the real scripts' --data-version): "original" reads the
  generator's sim_roomsweep_<exp>_exc<k>.csv (estimator as generated: --estimator hardware, i.e. S11 in dB as
  phase_cal.py uses it), "improvedv2" reads sim_roomsweep_<exp>_exc<k>_improvedv2.csv from
  reestimate_sim_improvedv2.py (the same channels, S11 magnitude in linear units), to compare with the real
  improvedv2 data.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                    # organized_multitag/roomsweeps_sim_diff0.4_jitter5cm_processing
ROOT = HERE.parent                                        # organized_multitag
SIM_DIR = ROOT / "roomsweeps_simulated_data_diffuse0.4_jitter5cm"
sys.path.insert(0, str(ROOT / "roomsweeps_processing"))    # roomsweeps_wall_distance (bidirectional, grid_region)

from roomsweeps_wall_distance import bidirectional, grid_region  # noqa: E402

with open(SIM_DIR / "run_config.pkl", "rb") as _f:
    SIM_CFG = pickle.load(_f)

TILE_CM = 46.0                                    # nominal length unit, as in the real scripts
TILE_M = SIM_CFG["TILE_M"]                        # true grid spacing (45.72 cm)
TAG_HEIGHT_M = SIM_CFG["Z_HEIGHT"]
(C_MIN, C_MAX), (R_MIN, R_MAX) = SIM_CFG["GRID_COLS"], SIM_CFG["GRID_ROWS"]
N_COLS, N_ROWS = 17, 8                            # the real labelled grid
N_ROWS_EXT = R_MAX - R_MIN + 1
EXT_BASE = 1000                                   # ids of grid points off the real grid start here
N_EXCITERS = SIM_CFG["N_EXCITERS"]
DIR0_REGIONS = {"Ext0": range(C_MIN, 0), "Edge02": range(0, 3), "Center0": range(3, 14), "Edge01": range(14, 17)}
DIR1_REGIONS = {"Edge10": range(0, 4), "Center1": range(4, 8), "Ext1": range(8, R_MAX + 1)}


def point_id(col, row):
    """Real floor label on the real 17 × 8 grid, EXT_BASE + index elsewhere on the extended grid."""
    col, row = int(col), int(row)
    if 0 <= col < N_COLS and 0 <= row < N_ROWS:
        return col * N_ROWS + row + 1
    return EXT_BASE + (col - C_MIN) * N_ROWS_EXT + (row - R_MIN)


def label_grid(n):
    """Grid-point id -> (col, row)."""
    n = int(n)
    if n < EXT_BASE:
        return divmod(n - 1, N_ROWS)
    c, r = divmod(n - EXT_BASE, N_ROWS_EXT)
    return c + C_MIN, r + R_MIN


def label_cols(labels):
    """Grid column of every id in an array of grid-point ids (vectorized label_grid(n)[0])."""
    labels = np.asarray(labels)
    return np.where(labels < EXT_BASE, (labels - 1) // N_ROWS, (labels - EXT_BASE) // N_ROWS_EXT + C_MIN)


def grid_xy(col, row):
    """(x, y) in metres (ExpRoom) of grid point (col, row)."""
    return np.array([SIM_CFG["X_COL0"] - col * TILE_M, SIM_CFG["Y_ROW0"] + row * TILE_M])


def _markers():
    rows = [(point_id(c, r), *grid_xy(c, r)) for c in range(C_MIN, C_MAX + 1) for r in range(R_MIN, R_MAX + 1)]
    return pd.DataFrame(rows, columns=["index", "x", "y"]).set_index("index").sort_index()


markers = _markers()


def link_part(ca, ra, cb, rb):
    """Part of the floor a link belongs to: (direction-0 region, direction-1 region) of its midpoint."""
    return f"{grid_region(DIR0_REGIONS, (ca + cb) / 2)}, {grid_region(DIR1_REGIONS, (ra + rb) / 2)}"


def find_walls():
    """ExpRoom's four wall faces as {name: (point, unit normal into the room, direction of the links parallel to it)}."""
    w = SIM_CFG["WALLS"]
    return {
        "Edge02 wall (x_max, beyond col 0)": (np.array([w["x_max"], 0.0]), np.array([-1.0, 0.0]), 1),
        "Edge01 wall (x_min, beyond col 16)": (np.array([w["x_min"], 0.0]), np.array([1.0, 0.0]), 1),
        "Row-1 wall (y_min, beyond row 1)": (np.array([0.0, w["y_min"]]), np.array([0.0, 1.0]), 0),
        "Row-8 wall (y_max, beyond row 8)": (np.array([0.0, w["y_max"]]), np.array([0.0, -1.0]), 0),
    }


def all_positions(source="all"):
    """{exp (str): DataFrame indexed by tag with columns label (grid-point id), col, row, source} from run_config."""
    out = {}
    for exp in SIM_CFG["EXPERIMENTS"]:
        src = SIM_CFG["EXP_SOURCE"][exp]
        if source != "all" and src != source:
            continue
        cells = SIM_CFG["TAG_CELLS"][exp]
        tags = sorted(cells)
        out[str(exp)] = pd.DataFrame({"label": [point_id(*cells[t]) for t in tags], "col": [cells[t][0] for t in tags],
                                      "row": [cells[t][1] for t in tags], "source": src},
                                     index=pd.Index(tags, name="tag"))
    return out


def traced_positions():
    """{(exp (str), tag): (x, y, z) in metres} of the positions the tags were traced at (nominal grid point + jitter),
    from SIM_DIR/tag_positions.csv. Jitter is drawn per experiment, so a grid point has a different position in every
    experiment."""
    d = pd.read_csv(SIM_DIR / "tag_positions.csv")
    return {(str(e), int(t)): (x, y, z) for e, t, x, y, z in d[["exp", "tag", "x", "y", "z"]].itertuples(index=False)}


def parse_exciter(value):
    """--exciter value -> int index or "runs"."""
    if str(value) == "runs":
        return "runs"
    k = int(value)
    if not 0 <= k < N_EXCITERS:
        raise ValueError(f"exciter {k} out of range 0–{N_EXCITERS - 1}")
    return k


def _exciters(exciter):
    return range(N_EXCITERS) if exciter == "runs" else [exciter]


DATA_VERSIONS = {"original": "", "improvedv2": "_improvedv2"}   # version -> CSV stem suffix
DATA_VERSION = "original"


def add_data_version_arg(ap):
    ap.add_argument("--data-version", choices=list(DATA_VERSIONS), default="original",
                    help="sim CSVs to read: the generator's (original; S11 in dB in the estimator, as phase_cal.py), "
                         "or the _improvedv2 ones from reestimate_sim_improvedv2.py (linear S11). Outputs then get "
                         "the version suffix")


def set_data_version(version):
    global DATA_VERSION
    if version not in DATA_VERSIONS:
        raise ValueError(f"unknown data version {version!r}, expected one of {list(DATA_VERSIONS)}")
    DATA_VERSION = version


def version_tag():
    """Suffix for output file names: '' for the original sim data, '_improvedv2' otherwise."""
    return DATA_VERSIONS[DATA_VERSION]


def exciter_csv(exp, k):
    d = SIM_DIR / str(exp)
    name = f"sim_roomsweep_{exp}_exc{k}{DATA_VERSIONS[DATA_VERSION]}.csv"
    return d / name if k == 0 else d / "other_exciters" / name


def has_experiment(exp, exciter=0):
    return all(exciter_csv(exp, k).exists() for k in _exciters(exciter))


def load_unidirectional(exp, exciter=0):
    """The experiment's real-format rows (Rx, Tx, Frequency (MHz), Run Exp Num, Unidirectional Phase (deg) / V / beta).
    exciter k: that exciter's CSV as run k; "runs": every exciter, as runs 0 … N_EXCITERS-1."""
    frames = [pd.read_csv(exciter_csv(exp, k)).assign(**{"Run Exp Num": k}) for k in _exciters(exciter)]
    return pd.concat(frames, ignore_index=True)


def load_bidir(exp, exciter=0):
    """Bidirectional table (T1, T2, freq, run, THETA, alpha) of one experiment, through the real bidirectional()."""
    return bidirectional(load_unidirectional(exp, exciter))


# ---------------------------------------------------------------- phase / attenuation noise (--phase-noise, --attn-noise)

PHASE_COL, V_COL, BETA_COL = "Unidirectional Phase (deg)", "Unidirectional V", "Unidirectional beta"


def load_noise_json(path):
    """JSON {"<freq MHz>": sd, ..., optional "default": sd} -> ({freq MHz (float): sd}, default or None)."""
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise SystemExit(f"{path}: expected a JSON object {{\"<freq MHz>\": sd, ...}}")
    default = raw.pop("default", None)
    table = {}
    for k, v in raw.items():
        try:
            table[float(k)] = float(v)
        except ValueError:
            raise SystemExit(f"{path}: key {k!r} is not a frequency in MHz (or \"default\")")
    if any(v < 0 for v in table.values()) or (default is not None and default < 0):
        raise SystemExit(f"{path}: standard deviations must be >= 0")
    return table, (None if default is None else float(default))


def noise_sd_map(freqs, table, default, path):
    """{freq: sd deg} for every frequency in freqs (MHz); frequencies missing from the JSON take "default"."""
    out, missing = {}, []
    for f in sorted(set(np.asarray(freqs, float))):
        if f in table:
            out[f] = table[f]
        elif default is not None:
            out[f] = default
        else:
            missing.append(f)
    if missing:
        raise SystemExit(f"{path}: no standard deviation for {', '.join(f'{f:g}' for f in missing)} MHz "
                         f"(add them or a \"default\")")
    return out


def noisy_bidir(raw, phase=None, attn=None):
    """Bidirectional table of raw (an experiment's real-format rows) with noise; phase / attn: (sd_map, level, rng) or
    None. Phase: zero-mean normal, sd in degrees. Attenuation: multiplicative exp(N(0, sd/100)), sd in percent.
    level "unidirectional": on every Rx/Tx row (phase; V and β independently), then bidirectional() as usual;
    "bidirectional": on θ̂ (mod π) / α̂ after bidirectional()."""
    def sd_of(freqs, spec):
        return freqs.astype(float).map(spec[0]).to_numpy()

    df = raw
    if (phase and phase[1] == "unidirectional") or (attn and attn[1] == "unidirectional"):
        df = raw.copy()
        if phase and phase[1] == "unidirectional":
            sd, rng = sd_of(df["Frequency (MHz)"], phase), phase[2]
            df[PHASE_COL] = (df[PHASE_COL] + rng.normal(0.0, 1.0, len(df)) * sd + 180.0) % 360.0 - 180.0
        if attn and attn[1] == "unidirectional":
            sd, rng = sd_of(df["Frequency (MHz)"], attn) / 100.0, attn[2]
            for col in (V_COL, BETA_COL):
                df[col] = df[col] * np.exp(rng.normal(0.0, 1.0, len(df)) * sd)
    b = bidirectional(df)
    if phase and phase[1] == "bidirectional":
        sd, rng = sd_of(b["freq"], phase), phase[2]
        b["THETA"] = (b["THETA"] + np.deg2rad(rng.normal(0.0, 1.0, len(b)) * sd)) % np.pi
    if attn and attn[1] == "bidirectional":
        sd, rng = sd_of(b["freq"], attn) / 100.0, attn[2]
        b["alpha"] = b["alpha"] * np.exp(rng.normal(0.0, 1.0, len(b)) * sd)
    return b
