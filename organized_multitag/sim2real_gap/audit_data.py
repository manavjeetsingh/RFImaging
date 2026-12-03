"""Dump (θ̂ unwrapped, α̂, y, meta) for the alllinks selection: 50-200 cm links, wall <= MAXWALL cm.
usage: audit_data.py real|sim|simall [real-version] [maxwall]"""
import sys, pickle
from pathlib import Path
ROOT = Path("/home/manaj/RFImaging/organized_multitag")
src = sys.argv[1]; ver = sys.argv[2] if len(sys.argv) > 2 else "improvedv3"; maxwall = float(sys.argv[3]) if len(sys.argv) > 3 else 100
if src == "real":
    sys.path.insert(0, str(ROOT / "roomsweeps_processing"))
    import roomsweeps_wall_distance_alllinks as A
    A.set_data_version(ver)
    pos = A.all_positions(); exps = [e for e in pos if A.has_experiment(e)]
    walls = A.find_walls()
    links = A.all_links(pos, exps, walls, 50, 200, None, False, maxwall, None)
    bidir = {e: A.load_bidir(e) for e in exps}
else:
    sys.path.insert(0, str(ROOT / "roomsweeps_sim_processing"))
    import roomsweeps_sim_wall_distance_alllinks as A
    A.sim.set_data_version("improvedv2")
    A.EXCITER = 0
    pos = A.all_positions("real" if src == "sim" else "all"); exps = [e for e in pos if A.has_experiment(e)]
    walls = A.find_walls()
    links = A.all_links(pos, exps, walls, 50, 200, None, False, maxwall, None)
    bidir = {e: A.load_bidir(e) for e in exps}
X, y, meta, freqs = A.build_dataset(links, bidir, (775, 995), True, False, True)
out = str(__import__('pathlib').Path(__file__).resolve().parent / 'cache') + f"/audit_{src}{'_'+ver if src=='real' else ''}_w{maxwall:g}.pkl"
pickle.dump(dict(X=X, y=y, meta=meta, freqs=freqs), open(out, "wb"))
print(src, X.shape, out)
