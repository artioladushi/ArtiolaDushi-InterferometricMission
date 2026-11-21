import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import json
import multiprocessing as mp
from problem import load

# usage: python scripts/solve_parallel.py <problem> [n_workers] [pool_iters] [rounds] [cont_iters] [first_seed]
# Runs the same pipeline as solve.py (pool annealing, then rounds of continuous moves) for several seeds at the
# same time, one per process, and keeps the best result. The algorithm is unchanged; only more seeds are tried
# in the same wall-clock time.


def run_one(job):
    name, seed, pool_iters, rounds, cont_iters = job
    from fast_search import search_from_pool
    from cont_search import refine_continuous
    prob = load(name)
    x, best = search_from_pool(prob, seed, pool_iters)
    stale = 0
    for r in range(rounds):
        if best >= prob.ceiling - 1e-9:
            break
        x2, s2 = refine_continuous(prob, x, seed * 100 + r, cont_iters)
        if s2 > best + 1e-12:
            x, best, stale = x2, s2, 0
        else:
            stale += 1
            if stale >= 3:
                break
    return seed, best, x.tolist()


if __name__ == "__main__":
    name = sys.argv[1]
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    pool_iters = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000_000
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    cont_iters = int(sys.argv[5]) if len(sys.argv) > 5 else 5_000_000
    first_seed = int(sys.argv[6]) if len(sys.argv) > 6 else 1

    prob = load(name)

    # Compile (and cache) the numba functions once here, so the workers do not all compile at the same time.
    from fast_search import search_from_pool
    from cont_search import refine_continuous
    x0, _ = search_from_pool(prob, 0, 1000)
    refine_continuous(prob, x0, 0, 1000)

    seeds = list(range(first_seed, first_seed + n_workers))
    with mp.Pool(n_workers) as pool:
        results = pool.map(run_one, [(name, s, pool_iters, rounds, cont_iters) for s in seeds])

    results.sort(key=lambda r: -r[1])
    print("\n=== RESULTS (seed: score) ===")
    for seed, sc, _ in results:
        print(f"seed {seed}: {sc:.10f}  (k = {round(sc * prob.WW)})")
    seed, best, x = results[0]

    final = prob.outdir() / "best_solution_final.json"
    old = json.load(open(final))["score"] if final.exists() else -1.0
    if best > old + 1e-12:
        with open(final, "w") as fh:
            json.dump({"score": best, "x": x}, fh)
        print("saved", final)
    else:
        print("existing", final, "is at least as good (", old, "); not overwritten")
    print(f"FINAL {prob.name}: best of {n_workers} seeds {best:.10f}, distinct baselines {round(best * prob.WW)}, ceiling {prob.ceiling:.6f}")