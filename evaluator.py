import numpy as np

G = 21            # grid size
H = G // 2        # centre cell index (10)
W = 2 * G - 1     # width of the autocorrelation (41)


def to_cells(p):
    """Scaled positions in (-1, 1), shape (n, 3) -> integer cells, same arithmetic as the official code."""
    return (p * G / 2 + H).astype(int)


def distinct_diffs(c2):
    """Number of distinct displacements between occupied cells of one plane. c2: (m, 2) ints."""
    c2 = np.unique(c2, axis=0)
    d = c2[:, None, :] - c2[None, :, :]
    code = (d[..., 0] + (G - 1)) * W + (d[..., 1] + (G - 1))
    return np.unique(code).size


def fill_factor(cells):
    """Sum of the three plane fill factors for one observation. cells: (n, 3) ints."""
    if len(cells) == 0:
        return 0.0
    total = 0
    for a, b in ((0, 1), (0, 2), (1, 2)):
        total += distinct_diffs(cells[:, [a, b]])
    return total / (W * W)


def make_pool(udp, n, rng):
    """Sample n candidate satellites; keep those that stay inside the grid at all three observations."""
    f = udp.inflation_factor
    S1, S2 = udp.stms[1], udp.stms[2]
    A1, B1 = S1[:3, :3], S1[:3, 3:]
    A2, B2 = S2[:3, :3], S2[:3, 3:]
    Binv = np.linalg.inv(B1)

    p0 = rng.uniform(-1, 1, (n, 3))                  # position at t = 0
    q1 = rng.uniform(-1, 1, (n, 3))                  # (scaled) position at t = 1 period
    v0 = (f * q1 - p0 @ A1.T) @ Binv.T               # velocity that produces it
    q2 = (p0 @ A2.T + v0 @ B2.T) / f                 # (scaled) position at t = 2 periods

    ok = (np.abs(v0).max(axis=1) <= 10) & (np.abs(q2).max(axis=1) < 1)
    p0, q1, v0, q2 = p0[ok], q1[ok], v0[ok], q2[ok]
    cells = np.stack([to_cells(p0), to_cells(q1), to_cells(q2)])   # shape (3, m, 3)
    return {"p0": p0, "v0": v0, "cells": cells}


def score(pool, idx):
    """Objective (positive, higher is better) for the satellites with indices idx."""
    return min(fill_factor(pool["cells"][t][idx]) for t in range(3))


def build_x(pool, idx):
    """Decision vector in the official layout: all dx, dy, dz, then all dvx, dvy, dvz."""
    return np.concatenate([pool["p0"][idx].T.ravel(), pool["v0"][idx].T.ravel()])
