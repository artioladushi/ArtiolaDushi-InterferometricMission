"""Annealing with continuous moves.

A move perturbs one satellite's position at t=0 and t=1 period by a small Gaussian step (or, with a small
probability, redraws it completely), recomputes the velocity that links them, and keeps the move only if the
satellite stays inside the grid at all three observations and the velocity stays within bounds. The distinct
baseline counters are updated incrementally in O(n), reusing _apply/_energy from fast_search.py.

Usage:
    python src/cont_search.py <problem> <start.json> <seed> <iters> [T0 T1 sigma p_global]
"""
import sys
import json
import time
import numpy as np
from numba import njit
from problem import load
from evaluator import to_cells
from fast_search import _apply, _energy, PLANES

LIM = 0.999999999


@njit(cache=True)
def _cell(v, G):
    # same arithmetic as evaluator.to_cells: (p * G / 2 + G // 2).astype(int)
    return int(v * G / 2.0 + G // 2)


@njit(cache=True)
def _make_candidate(p0, q1w, A1, B1, Binv, A2, B2, f, v, cells, G):
    """Given wanted positions p0 (t=0) and q1w (scaled, t=1 period), compute the velocity v and the cells at
    the three observations. Returns False if the satellite is not valid."""
    for a in range(3):
        if abs(p0[a]) >= LIM or abs(q1w[a]) >= LIM:
            return False
    r = np.empty(3)
    for a in range(3):
        r[a] = f * q1w[a] - (A1[a, 0] * p0[0] + A1[a, 1] * p0[1] + A1[a, 2] * p0[2])
    for a in range(3):
        v[a] = Binv[a, 0] * r[0] + Binv[a, 1] * r[1] + Binv[a, 2] * r[2]
        if abs(v[a]) > 10.0:
            return False
    for a in range(3):
        # re-derive q1 from (p0, v) so the cells match what the official code will compute
        q1 = (A1[a, 0] * p0[0] + A1[a, 1] * p0[1] + A1[a, 2] * p0[2]
              + B1[a, 0] * v[0] + B1[a, 1] * v[1] + B1[a, 2] * v[2]) / f
        q2 = (A2[a, 0] * p0[0] + A2[a, 1] * p0[1] + A2[a, 2] * p0[2]
              + B2[a, 0] * v[0] + B2[a, 1] * v[1] + B2[a, 2] * v[2]) / f
        if abs(q1) >= LIM or abs(q2) >= LIM:
            return False
        cells[0, a] = _cell(p0[a], G)
        cells[1, a] = _cell(q1, G)
        cells[2, a] = _cell(q2, G)
    return True


@njit(cache=True)
def anneal_cont(px, py, P0, V0, A1, B1, Binv, A2, B2, f,
                iters, T0, T1, seed, sigma, p_global, report, G, target):
    """px, py: (3, 3, n+1) int32 cells per (time, plane, satellite); slot n is scratch.
    P0, V0: (n+1, 3) initial positions / velocities (slot n unused)."""
    np.random.seed(seed)
    W = 2 * G - 1
    WW = W * W
    n = P0.shape[0] - 1
    sel = np.arange(n)
    pa = np.array([0, 0, 1])
    pb = np.array([1, 2, 2])
    cnt = np.zeros((3, 3, WW), np.int32)
    nz = np.zeros((3, 3), np.int64)
    for k in range(n):
        _apply(cnt, nz, px, py, sel, k, -1, k, 1, G)
    e, s = _energy(nz, WW)
    best_s = s
    bestP = P0[:n].copy()
    bestV = V0[:n].copy()

    p0 = np.empty(3)
    q1w = np.empty(3)
    v = np.empty(3)
    cells = np.empty((3, 3), np.int64)
    accepted = 0

    for it in range(iters):
        if best_s >= target:
            print("reached the ceiling at iter", it)
            break
        if it % report == 0:
            print("iter", it, "current", s, "best", best_s, "accepted", accepted)
        T = T0 * (T1 / T0) ** (it / iters)
        i = np.random.randint(0, n)
        ok = False
        if np.random.random() < p_global:
            for _ in range(3000):
                for a in range(3):
                    p0[a] = np.random.uniform(-1.0, 1.0)
                    q1w[a] = np.random.uniform(-1.0, 1.0)
                if _make_candidate(p0, q1w, A1, B1, Binv, A2, B2, f, v, cells, G):
                    ok = True
                    break
        else:
            for a in range(3):
                q1cur = (A1[a, 0] * P0[i, 0] + A1[a, 1] * P0[i, 1] + A1[a, 2] * P0[i, 2]
                         + B1[a, 0] * V0[i, 0] + B1[a, 1] * V0[i, 1] + B1[a, 2] * V0[i, 2]) / f
                p0[a] = P0[i, a] + sigma * np.random.normal(0.0, 1.0)
                q1w[a] = q1cur + sigma * np.random.normal(0.0, 1.0)
            ok = _make_candidate(p0, q1w, A1, B1, Binv, A2, B2, f, v, cells, G)
        if not ok:
            continue

        for t in range(3):
            for pl in range(3):
                px[t, pl, n] = cells[t, pa[pl]]
                py[t, pl, n] = cells[t, pb[pl]]

        _apply(cnt, nz, px, py, sel, n, i, i, -1, G)
        _apply(cnt, nz, px, py, sel, n, i, n, 1, G)
        e2, s2 = _energy(nz, WW)
        if e2 >= e or np.random.random() < np.exp((e2 - e) / T):
            for t in range(3):
                for pl in range(3):
                    px[t, pl, i] = px[t, pl, n]
                    py[t, pl, i] = py[t, pl, n]
            for a in range(3):
                P0[i, a] = p0[a]
                V0[i, a] = v[a]
            e = e2
            s = s2
            accepted += 1
            if s > best_s:
                best_s = s
                bestP = P0[:n].copy()
                bestV = V0[:n].copy()
        else:
            _apply(cnt, nz, px, py, sel, n, i, n, -1, G)
            _apply(cnt, nz, px, py, sel, n, i, i, 1, G)
    return best_s, bestP, bestV


def prepare(x, prob):
    """Build the arrays anneal_cont needs from a decision vector x."""
    N, G, udp_obj = prob.N, prob.G, prob.udp
    p0 = x[:3 * N].reshape(3, N).T
    v0 = x[3 * N:].reshape(3, N).T
    f = udp_obj.inflation_factor
    S1, S2 = udp_obj.stms[1], udp_obj.stms[2]
    A1, B1 = np.ascontiguousarray(S1[:3, :3]), np.ascontiguousarray(S1[:3, 3:])
    A2, B2 = np.ascontiguousarray(S2[:3, :3]), np.ascontiguousarray(S2[:3, 3:])
    q1 = (p0 @ A1.T + v0 @ B1.T) / f
    q2 = (p0 @ A2.T + v0 @ B2.T) / f
    cells = np.stack([to_cells(p0, G), to_cells(q1, G), to_cells(q2, G)])      # (3, N, 3)
    px = np.zeros((3, 3, N + 1), np.int32)
    py = np.zeros((3, 3, N + 1), np.int32)
    for t in range(3):
        for pl, (a, b) in enumerate(PLANES):
            px[t, pl, :N] = cells[t][:, a]
            py[t, pl, :N] = cells[t][:, b]
    P0 = np.zeros((N + 1, 3))
    V0 = np.zeros((N + 1, 3))
    P0[:N] = p0
    V0[:N] = v0
    Binv = np.ascontiguousarray(np.linalg.inv(B1))
    return px, py, P0, V0, A1, B1, Binv, A2, B2, f


def refine_continuous(prob, x, seed, iters, T0=0.0012, T1=0.00005, sigma=0.06, p_global=0.05):
    """Continue from decision vector x. Returns (x_best, official score); never worse than the start."""
    args = prepare(x, prob)
    t0 = time.time()
    best_s, bP, bV = anneal_cont(*args, iters, T0, T1, seed, sigma, p_global,
                                 max(iters // 20, 1), prob.G, prob.ceiling - 1e-9)
    print(f"search time: {time.time() - t0:.0f}s (includes compile on the first run)")
    xn = np.concatenate([bP.T.ravel(), bV.T.ravel()])
    official = -prob.udp.fitness(xn)[0]
    print("my score:      ", best_s)
    print("official score:", official)
    return xn, official


if __name__ == "__main__":
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    prob = load(sys.argv[1])
    infile = sys.argv[2]
    seed = int(sys.argv[3])
    iters = int(sys.argv[4])
    T0 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0012
    T1 = float(sys.argv[6]) if len(sys.argv) > 6 else 0.00005
    sigma = float(sys.argv[7]) if len(sys.argv) > 7 else 0.06
    p_global = float(sys.argv[8]) if len(sys.argv) > 8 else 0.05

    x = np.array(json.load(open(infile))["x"])
    print("start (official):", -prob.udp.fitness(x)[0])
    xn, official = refine_continuous(prob, x, seed, iters, T0, T1, sigma, p_global)
    out = prob.outdir("cont") / f"cont_seed{seed}.json"
    with open(out, "w") as fh:
        json.dump({"score": official, "x": xn.tolist()}, fh)
    print("saved", out)