import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import sys
import json
import time
import numpy as np
from udp_halo import udp
from evaluator import make_pool, build_x, to_cells
from fast_search import anneal_nb, PLANES

infile = sys.argv[1]
seed = int(sys.argv[2])
iters = int(sys.argv[3])
T0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0006
T1 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.00003

N = 40
x = np.array(json.load(open(infile))["x"])
print("start (official):", -udp.fitness(x)[0])

p0 = x[:3 * N].reshape(3, N).T
v0 = x[3 * N:].reshape(3, N).T
f = udp.inflation_factor
S1, S2 = udp.stms[1], udp.stms[2]
q1 = (p0 @ S1[:3, :3].T + v0 @ S1[:3, 3:].T) / f
q2 = (p0 @ S2[:3, :3].T + v0 @ S2[:3, 3:].T) / f
saved_cells = np.stack([to_cells(p0), to_cells(q1), to_cells(q2)])

rng = np.random.default_rng(seed)
pool = make_pool(udp, 2_000_000, rng)
m = len(pool["p0"])
pool["p0"] = np.vstack([pool["p0"], p0])
pool["v0"] = np.vstack([pool["v0"], v0])
pool["cells"] = np.concatenate([pool["cells"], saved_cells], axis=1)
print("pool size:", m + N)

cells = pool["cells"]
px = np.stack([np.stack([cells[t][:, a] for a, b in PLANES]) for t in range(3)]).astype(np.int32)
py = np.stack([np.stack([cells[t][:, b] for a, b in PLANES]) for t in range(3)]).astype(np.int32)

sel = np.arange(m, m + N, dtype=np.int64)
t0 = time.time()
best_s, best_sel = anneal_nb(px, py, sel, iters, T0, T1, seed, max(iters // 20, 1))
print(f"search time: {time.time() - t0:.0f}s")

xn = build_x(pool, best_sel)
official = -udp.fitness(xn)[0]
print("my score:      ", best_s)
print("official score:", official)
json.dump({"score": official, "x": xn.tolist()}, open(f"results/fast/refined_seed{seed}.json", "w"))