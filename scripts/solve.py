import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import json
import numpy as np
from problem import load
from fast_search import search_from_pool
from cont_search import refine_continuous

# usage: python scripts/solve.py <problem> [seed] [pool_iters] [rounds] [cont_iters]
# Pool-based annealing first, then rounds of continuous moves, each starting from the best so far.
# Stops at the ceiling, or after 3 rounds in a row without improvement.
prob = load(sys.argv[1])
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
pool_iters = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000_000
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 10
cont_iters = int(sys.argv[5]) if len(sys.argv) > 5 else 5_000_000
eps = 1e-12
done = lambda s: s >= prob.ceiling - 1e-9

final = prob.outdir() / "best_solution_final.json"


def save_if_better(x, score):
    """Writes results/<problem>/best_solution_final.json only if it beats what is already there."""
    old = json.load(open(final))["score"] if final.exists() else -1.0
    if score > old + eps:
        with open(final, "w") as fh:
            json.dump({"score": score, "x": x.tolist()}, fh)
        print("saved", final)
    else:
        print("existing", final, "is at least as good (", old, "); not overwritten")


print("=== pool-based annealing ===")
x, best = search_from_pool(prob, seed, pool_iters)
save_if_better(x, best)
stale = 0
for r in range(rounds):
    if done(best):
        break
    print(f"=== continuous moves, round {r + 1} (best so far {best:.10f}) ===")
    x2, s2 = refine_continuous(prob, x, seed * 100 + r, cont_iters)
    if s2 > best + eps:
        x, best, stale = x2, s2, 0
        save_if_better(x, best)
    else:
        stale += 1
        if stale >= 3:
            print("3 rounds without improvement: stopping")
            break

print(f"FINAL {prob.name}: score {best:.10f}, distinct baselines {round(best * prob.WW)}, ceiling {prob.ceiling:.6f}")