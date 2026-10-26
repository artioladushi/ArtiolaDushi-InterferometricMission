import sys
import json
import time
import numpy as np
from numba import njit
from udp_halo import udp
from evaluator import make_pool, build_x

G = 21
W = 2 * G - 1
WW = W * W
PLANES = ((0, 1), (0, 2), (1, 2))


@njit(cache=True)
def _apply(cnt, nz, px, py, sel, n, skip, s, sign):
    """Add (sign=+1) or remove (sign=-1) satellite s against sel[0:n] (except position skip)."""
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
def _energy(nz):
    f0 = (nz[0, 0] + nz[0, 1] + nz[0, 2]) / WW
    f1 = (nz[1, 0] + nz[1, 1] + nz[1, 2]) / WW
    f2 = (nz[2, 0] + nz[2, 1] + nz[2, 2]) / WW
    mn = min(f0, min(f1, f2))
    return mn + 0.1 * (f0 + f1 + f2) / 3.0, mn


@njit(cache=True)
def anneal_nb(px, py, sel, iters, T0, T1, seed, report):
    np.random.seed(seed)
    m = px.shape[2]
    n = sel.shape[0]
    cnt = np.zeros((3, 3, WW), np.int32)
    nz = np.zeros((3, 3), np.int64)
    for k in range(n):
        _apply(cnt, nz, px, py, sel, k, -1, sel[k], 1)
    e, s = _energy(nz)
    best_s = s
    best_sel = sel.copy()
    for it in range(iters):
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
        _apply(cnt, nz, px, py, sel, n, i, old, -1)
        _apply(cnt, nz, px, py, sel, n, i, new, 1)
        e2, s2 = _energy(nz)
        if e2 >= e or np.random.random() < np.exp((e2 - e) / T):
            sel[i] = new
            e = e2
            s = s2
            if s > best_s:
                best_s = s
                best_sel = sel.copy()
        else:
            _apply(cnt, nz, px, py, sel, n, i, new, -1)
            _apply(cnt, nz, px, py, sel, n, i, old, 1)
        if it % report == 0:
            print("iter", it, "current", s, "best", best_s)
    return best_s, best_sel


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 5_000_000
    T0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.004
    T1 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.00005

    rng = np.random.default_rng(seed)
    pool = make_pool(udp, 2_000_000, rng)
    cells = pool["cells"]                      # (3, m, 3)
    m = cells.shape[1]
    print("pool size:", m)

    px = np.stack([np.stack([cells[t][:, a] for a, b in PLANES]) for t in range(3)]).astype(np.int32)
    py = np.stack([np.stack([cells[t][:, b] for a, b in PLANES]) for t in range(3)]).astype(np.int32)

    sel = rng.choice(m, 40, replace=False).astype(np.int64)
    t0 = time.time()
    best_s, best_sel = anneal_nb(px, py, sel, iters, T0, T1, seed, max(iters // 20, 1))
    print(f"search time: {time.time() - t0:.0f}s (includes compile on the first run)")

    x = build_x(pool, best_sel)
    official = -udp.fitness(x)[0]
    print("my score:      ", best_s)
    print("official score:", official)

    with open(f"results/fast/fast_solution_seed{seed}.json", "w") as fh:
        json.dump({"score": official, "x": x.tolist()}, fh)