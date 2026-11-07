import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import time
import numpy as np
from problem import load
from evaluator import make_pool, score
from fast_search import search_from_pool

# usage: python scripts/bench.py <problem> [n_seeds] [iters]
prob = load(sys.argv[1])
n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
iters = int(sys.argv[3]) if len(sys.argv) > 3 else 1_000_000

# 1) baseline: random N-subsets of the pool of valid satellites (no search at all)
rng = np.random.default_rng(0)
pool = make_pool(prob.udp, 2_000_000, rng)
m = len(pool["p0"])
rand = [score(pool, rng.choice(m, prob.N, replace=False), prob.G) for _ in range(200)]

# 2) warm-up run, so numba's compile time is not counted in the timings
search_from_pool(prob, 0, 1000)

# 3) timed runs with different seeds (each includes building the pool)
scores, times = [], []
for seed in range(1, n_seeds + 1):
    t = time.time()
    x, s = search_from_pool(prob, seed, iters)
    times.append(time.time() - t)
    scores.append(s)

print()
print(f"=== SUMMARY {prob.name}: N={prob.N}, grid {prob.G}, {iters} iterations, {n_seeds} seeds ===")
print(f"random subsets of the pool (200): mean {np.mean(rand):.6f}  max {np.max(rand):.6f}")
print(f"annealing scores: {[round(s, 6) for s in scores]}")
print(f"annealing: best {max(scores):.6f}  mean {np.mean(scores):.6f}  min {min(scores):.6f}  std {np.std(scores):.6f}")
print(f"ceiling {prob.ceiling:.6f}; seeds that reached it: {sum(s >= prob.ceiling - 1e-9 for s in scores)} of {n_seeds}")
print(f"time per run: mean {np.mean(times):.1f}s  (a run stops early if it reaches the ceiling)")
