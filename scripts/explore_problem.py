import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import numpy as np
from problem import load
from evaluator import make_pool

# usage: python scripts/explore_problem.py <problem>
prob = load(sys.argv[1])
udp = prob.udp
print(f"problem {prob.name}: N={prob.N} satellites, grid {prob.G}x{prob.G}, inflation {prob.f}")
print(f"theoretical ceiling = {prob.ceiling:.6f}  (= {round(prob.ceiling * prob.WW)}/{prob.WW})")
for k, stm in enumerate(udp.stms):
    print(f"time {k}: singular values of the position rows =", np.round(np.linalg.svd(stm[:3, :], compute_uv=False), 3))

B1 = udp.stms[1][:3, 3:]
c = np.linalg.cond(B1)
print("cond(B1) =", c, "(velocity -> position after 1 period; must be finite for the reparametrization)")
if not np.isfinite(c) or c > 1e8:
    raise SystemExit("B1 is (nearly) singular: the pool-based search will not work for this orbit.")

rng = np.random.default_rng(0)
n = 200000
pool = make_pool(udp, n, rng)
print(f"valid fraction of random candidates after reparametrization: {len(pool['p0']) / n:.4f} ({len(pool['p0'])} of {n})")