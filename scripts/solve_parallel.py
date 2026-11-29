import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import csv
import json
import time
import multiprocessing as mp
from problem import load

# usage: python scripts/solve_parallel.py <problem> [n_workers] [pool_iters] [rounds] [cont_iters] [first_seed] [n_seeds]
#   n_workers   how many processes run at the same time
#   n_seeds     how many seeds in total (default = n_workers). With more seeds than workers, a worker that
#               finishes starts the next seed immediately, so no core sits idle at the end.
# Each seed runs the same pipeline as solve.py (pool annealing, then rounds of continuous moves). The best result
# is saved as soon as a seed finishes (only if it beats the existing one), and every round is logged to
# results/<problem>/rounds_log.csv so that the behaviour of the seeds can be studied afterwards.


def run_one(job):
    name, seed, pool_iters, rounds, cont_iters = job
    from fast_search import search_from_pool
    from cont_search import refine_continuous
    prob = load(name)
    log = []
    t = time.time()
    x, best = search_from_pool(prob, seed, pool_iters)
    log.append((seed, 0, best, time.time() - t))
    stale = 0
    for r in range(rounds):
        if best >= prob.ceiling - 1e-9:
            break
        t = time.time()
        x2, s2 = refine_continuous(prob, x, seed * 100 + r, cont_iters)
        log.append((seed, r + 1, s2, time.time() - t))
        if s2 > best + 1e-12:
            x, best, stale = x2, s2, 0
        else:
            stale += 1
            if stale >= 3:
                break
    return seed, best, x.tolist(), log


def save_if_better(prob, best, x):
    final = prob.outdir() / "best_solution_final.json"
    old = json.load(open(final))["score"] if final.exists() else -1.0
    if best > old + 1e-12:
        with open(final, "w") as fh:
            json.dump({"score": best, "x": x}, fh)
        print(f"saved {final} (k = {round(best * prob.WW)})", flush=True)
        return True
    return False


if __name__ == "__main__":
    name = sys.argv[1]
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    pool_iters = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000_000
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    cont_iters = int(sys.argv[5]) if len(sys.argv) > 5 else 5_000_000
    first_seed = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    n_seeds = int(sys.argv[7]) if len(sys.argv) > 7 else n_workers

    prob = load(name)

    # Compile (and cache) the numba functions once here, so the workers do not all compile at the same time.
    from fast_search import search_from_pool
    from cont_search import refine_continuous
    x0, _ = search_from_pool(prob, 0, 1000)
    refine_continuous(prob, x0, 0, 1000)

    seeds = list(range(first_seed, first_seed + n_seeds))
    jobs = [(name, s, pool_iters, rounds, cont_iters) for s in seeds]
    results, all_logs = [], []
    saved_any = False
    t_start = time.time()
    with mp.Pool(n_workers) as pool:
        for seed, best, x, log in pool.imap_unordered(run_one, jobs):
            results.append((seed, best, x))
            all_logs.extend(log)
            print(f"seed {seed} finished: {best:.10f} (k = {round(best * prob.WW)})", flush=True)
            saved_any = save_if_better(prob, best, x) or saved_any
    wall = time.time() - t_start

    log_path = prob.outdir() / "rounds_log.csv"
    new_file = not log_path.exists()
    run_id = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["run", "seed", "round", "score", "k", "seconds"])
        for seed, rnd, sc, dt in sorted(all_logs):
            w.writerow([run_id, seed, rnd, f"{sc:.10f}", round(sc * prob.WW), f"{dt:.1f}"])

    results.sort(key=lambda r: -r[1])
    print("\n=== RESULTS (seed: score) ===")
    for seed, sc, _ in results:
        print(f"seed {seed}: {sc:.10f}  (k = {round(sc * prob.WW)})")
    cont_times = [dt for _, rnd, _, dt in all_logs if rnd > 0]
    if cont_times:
        print(f"timing: wall {wall:.0f}s; {len(cont_times)} continuous rounds, mean {sum(cont_times) / len(cont_times):.1f}s per round")
    print(f"log appended to {log_path}")
    best_seed, best, _ = results[0]
    if not saved_any:
        print("best_solution_final.json was not changed: the existing solution is at least as good")
    print(f"FINAL {prob.name}: best of {n_seeds} seeds {best:.10f}, distinct baselines {round(best * prob.WW)}, ceiling {prob.ceiling:.6f}")