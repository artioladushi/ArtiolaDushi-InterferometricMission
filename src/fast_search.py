"""Simulated annealing over subsets of a pool of valid satellites, with O(n) incremental updates.

Usage (from anywhere):
    python src/fast_search.py <problem> <seed> <iters> [T0 T1]      problem: halo | dro | tiny
"""
import sys
import json
import time
import numpy as np
from numba import njit
from problem import load
from evaluator import make_pool, build_x

PLANES = ((0, 1), (0, 2), (1, 2))


@njit(cache=True)
def _apply(cnt, nz, px, py, sel, n, skip, s, sign, G):
    """Add (sign=+1) or remove (sign=-1) satellite s against sel[0:n] (except position skip).
    G is passed in (not a global) so a cached compilation can never use the wrong grid size."""
    W = 2 * G - 1
    code0 = (G - 1) * W + (G - 1)
    for t in range(3):
        for p in range(3):
            x = px[t, p, s]
            y = py[t, p, s]
            # self term (displacement 0)
            if sign > 0:
                if cnt[t, p, code0] == 0:
                    nz[t, p] += 1
                cnt[t, p, code0] += 1
            else:
                cnt[t, p, code0] -= 1
                if cnt[t, p, code0] == 0:
                    nz[t, p] -= 1
            for j in range(n):
                if j == skip:
                    continue
                u = sel[j]
                dx = x - px[t, p, u]
                dy = y - py[t, p, u]
                c1 = (dx + G - 1) * W + (dy + G - 1)
                c2 = (-dx + G - 1) * W + (-dy + G - 1)
                if sign > 0:
                    if cnt[t, p, c1] == 0:
                        nz[t, p] += 1
                    cnt[t, p, c1] += 1
                    if cnt[t, p, c2] == 0:
                        nz[t, p] += 1
                    cnt[t, p, c2] += 1
                else:
                    cnt[t, p, c1] -= 1
                    if cnt[t, p, c1] == 0:
                        nz[t, p] -= 1
                    cnt[t, p, c2] -= 1
                    if cnt[t, p, c2] == 0:
                        nz[t, p] -= 1


@njit(cache=True)
def _energy(nz, WW):
    f0 = (nz[0, 0] + nz[0, 1] + nz[0, 2]) / WW
    f1 = (nz[1, 0] + nz[1, 1] + nz[1, 2]) / WW
    f2 = (nz[2, 0] + nz[2, 1] + nz[2, 2]) / WW
    mn = min(f0, min(f1, f2))
    return mn + 0.1 * (f0 + f1 + f2) / 3.0, mn


@njit(cache=True)
def anneal_nb(px, py, sel, iters, T0, T1, seed, report, G, target):
    """Stops early when the score reaches `target` (the theoretical ceiling for the instance)."""
    np.random.seed(seed)
    W = 2 * G - 1
    WW = W * W
    m = px.shape[2]
    n = sel.shape[0]
    cnt = np.zeros((3, 3, WW), np.int32)
    nz = np.zeros((3, 3), np.int64)
    for k in range(n):
        _apply(cnt, nz, px, py, sel, k, -1, sel[k], 1, G)
    e, s = _energy(nz, WW)
    best_s = s
    best_sel = sel.copy()
    for it in range(iters):
        if best_s >= target:
            print("reached the ceiling at iter", it)
            break
        T = T0 * (T1 / T0) ** (it / iters)
        i = np.random.randint(0, n)
        new = np.random.randint(0, m)
        dup = False
        for j in range(n):
            if sel[j] == new:
                dup = True
                break
        if dup:
            continue
        old = sel[i]
        _apply(cnt, nz, px, py, sel, n, i, old, -1, G)
        _apply(cnt, nz, px, py, sel, n, i, new, 1, G)
        e2, s2 = _energy(nz, WW)
        if e2 >= e or np.random.random() < np.exp((e2 - e) / T):
            sel[i] = new
            e = e2
            s = s2
            if s > best_s:
                best_s = s
                best_sel = sel.copy()
        else:
            _apply(cnt, nz, px, py, sel, n, i, new, -1, G)
            _apply(cnt, nz, px, py, sel, n, i, old, 1, G)
        if it % report == 0:
            print("iter", it, "current", s, "best", best_s)
    return best_s, best_sel


def build_planes(cells):
    """cells (3, m, 3) -> px, py of shape (3 times, 3 planes, m) as int32."""
    px = np.stack([np.stack([cells[t][:, a] for a, b in PLANES]) for t in range(3)]).astype(np.int32)
    py = np.stack([np.stack([cells[t][:, b] for a, b in PLANES]) for t in range(3)]).astype(np.int32)
    return px, py


def search_from_pool(prob, seed, iters, T0=0.004, T1=0.00005, pool_samples=2_000_000):
    """Build a pool of valid satellites and anneal over N-subsets. Returns (x, official score)."""
    rng = np.random.default_rng(seed)
    pool = make_pool(prob.udp, pool_samples, rng)
    m = len(pool["p0"])
    print("pool size:", m)
    if m < prob.N:
        raise SystemExit(f"only {m} valid candidates for {prob.N} satellites; "
                         "the reparametrization may not suit this orbit (run scripts/explore_problem.py)")
    px, py = build_planes(pool["cells"])
    sel = rng.choice(m, prob.N, replace=False).astype(np.int64)
    t0 = time.time()
    best_s, best_sel = anneal_nb(px, py, sel, iters, T0, T1, seed, max(iters // 20, 1),
                                 prob.G, prob.ceiling - 1e-9)
    print(f"search time: {time.time() - t0:.0f}s (includes compile on the first run)")
    x = build_x(pool, best_sel)
    official = -prob.udp.fitness(x)[0]
    print("my score:      ", best_s)
    print("official score:", official)
    return x, official


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    prob = load(sys.argv[1])
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 5_000_000
    T0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.004
    T1 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.00005
    x, official = search_from_pool(prob, seed, iters, T0, T1)
    out = prob.outdir("fast") / f"fast_solution_seed{seed}.json"
    with open(out, "w") as fh:
        json.dump({"score": official, "x": x.tolist()}, fh)
    print("saved", out)