import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import csv
import json
import time
import multiprocessing as mp
import numpy as np
from problem import load

# usage: python scripts/polish_parallel.py <problem> [n_workers] [rounds] [cont_iters] [first_seed] [n_seeds] [start.json]
# Takes an existing solution (default: results/<problem>/best_solution_final.json) and tries to improve it with
# several seeds at the same time. Each seed runs rounds of continuous moves from that solution and stops after 3
# rounds in a row without improvement. The best result is saved only if it beats the existing one, so this can
# never make the saved solution worse.


def run_one(job):
    name, seed, rounds, cont_iters, start_path = job
    from cont_search import refine_continuous
    prob = load(name)
    x = np.array(json.load(open(start_path))["x"])
    best = -prob.udp.fitness(x)[0]
    log = []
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
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    cont_iters = int(sys.argv[4]) if len(sys.argv) > 4 else 5_000_000
    first_seed = int(sys.argv[5]) if len(sys.argv) > 5 else 201
    n_seeds = int(sys.argv[6]) if len(sys.argv) > 6 else n_workers
    prob = load(name)
    start_path = sys.argv[7] if len(sys.argv) > 7 else str(prob.outdir() / "best_solution_final.json")

    x0 = np.array(json.load(open(start_path))["x"])
    start_score = -prob.udp.fitness(x0)[0]
    print(f"start: {start_path}  score {start_score:.10f} (k = {round(start_score * prob.WW)})")

    # Compile (and cache) the numba functions once here so the workers do not all compile at the same time.
    from cont_search import refine_continuous
    refine_continuous(prob, x0, 0, 1000)

    seeds = list(range(first_seed, first_seed + n_seeds))
    jobs = [(name, s, rounds, cont_iters, start_path) for s in seeds]
    results, all_logs, saved_any = [], [], False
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
    run_id = time.strftime("%Y-%m-%d %H:%M:%S") + " polish"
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
    print(f"timing: wall {wall:.0f}s")
    if not saved_any:
        print("best_solution_final.json was not changed: no seed improved it")
    print(f"FINAL {prob.name}: start k = {round(start_score * prob.WW)}, best k = {round(results[0][1] * prob.WW)}, ceiling {prob.ceiling:.6f}")