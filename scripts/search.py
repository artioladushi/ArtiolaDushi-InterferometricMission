import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import json
import time
import numpy as np
from udp_halo import udp
from evaluator import make_pool, fill_factor, build_x


def energy(pool, idx):
    """Returns (guide value for annealing, true score = min over the 3 observations)."""
    f = [fill_factor(pool["cells"][t][idx]) for t in range(3)]
    return min(f) + 0.1 * float(np.mean(f)), min(f)


def anneal(pool, iters, T0, T1, rng, n=40):
    m = len(pool["p0"])
    idx = rng.choice(m, n, replace=False)
    e, s = energy(pool, idx)
    best_s, best_idx = s, idx.copy()
    t_start = time.time()

    for it in range(iters):
        T = T0 * (T1 / T0) ** (it / iters)      # geometric cooling
        i = rng.integers(n)                      # which satellite to replace
        new = rng.integers(m)                    # candidate from the pool
        if new in idx:
            continue
        old = idx[i]
        idx[i] = new
        e2, s2 = energy(pool, idx)
        if e2 >= e or rng.random() < np.exp((e2 - e) / T):
            e, s = e2, s2
            if s > best_s:
                best_s, best_idx = s, idx.copy()
        else:
            idx[i] = old                         # reject: undo the swap

        if it % 5000 == 0:
            print(f"iter {it:6d}  current {s:.4f}  best {best_s:.4f}  ({time.time() - t_start:.0f}s)")
    return best_s, best_idx

if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 200000

    rng = np.random.default_rng(seed)
    pool = make_pool(udp, 1_200_000, rng)
    print("pool size:", len(pool["p0"]))

    best_s, best_idx = anneal(pool, iters=iters, T0=0.005, T1=0.0001, rng=rng)

    x = build_x(pool, best_idx)
    official = -udp.fitness(x)[0]
    print("my score:      ", best_s)
    print("official score:", official)

    with open(f"results/halo/annealing_slow/best_solution_seed{seed}.json", "w") as fh:
        json.dump({"score": official, "x": x.tolist()}, fh)