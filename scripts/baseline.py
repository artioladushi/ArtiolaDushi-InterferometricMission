import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import time
import numpy as np
from scipy.optimize import differential_evolution
from udp_halo import udp

lb, ub = (np.array(b) for b in udp.get_bounds())
f = lambda x: udp.fitness(x)[0]

# 1) random search on the raw 240 variables
rng = np.random.default_rng(0)
N = 20000
t = time.time()
best = 0.0
for _ in range(N):
    best = min(best, f(rng.uniform(lb, ub)))
print(f"random search: {-best:.4f}  ({N} evals, {time.time() - t:.0f}s)")

# 2) differential evolution on the raw 240 variables
t = time.time()
res = differential_evolution(f, list(zip(lb, ub)), popsize=5, maxiter=30,
                             seed=0, polish=False, tol=0)
print(f"DE: {-res.fun:.4f}  ({res.nfev} evals, {time.time() - t:.0f}s)")