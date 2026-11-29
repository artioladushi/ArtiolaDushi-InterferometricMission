"""Draws two kinds of figures from the saved results.

    python scripts/make_figures.py            # all three problems
    python scripts/make_figures.py halo dro   # only some

figures/<problem>_formation.png   occupied grid cells of the best solution, 3 moments x 3 planes
figures/<problem>_rounds.png      score of every seed after every continuous round (from rounds_log.csv)
"""
import sys, json, pathlib, csv
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from problem import load, ROOT
from evaluator import to_cells, distinct_diffs

PLANES = ((0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ"))
TIMES = ("t = 0", "t = 1 period", "t = 2 periods")


def positions(x, udp):
    """Scaled positions of all satellites at the three moments, shape (3, N, 3)."""
    N, f = udp.n_sat, udp.inflation_factor
    p0 = x[:3 * N].reshape(3, N).T
    v0 = x[3 * N:].reshape(3, N).T
    out = [p0]
    for t in (1, 2):
        S = udp.stms[t]
        out.append((p0 @ S[:3, :3].T + v0 @ S[:3, 3:].T) / f)
    return np.array(out)


def formation_figure(prob, x, path):
    G = prob.G
    pos = positions(x, prob.udp)
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), constrained_layout=True)
    for t in range(3):
        cells = to_cells(pos[t], G)
        for j, (a, b, name) in enumerate(PLANES):
            c2 = np.unique(cells[:, [a, b]], axis=0)
            k = distinct_diffs(c2, G)
            ax = axes[t, j]
            ax.scatter(c2[:, 0], c2[:, 1], s=22, color="#1f5fa8")
            ax.set_xlim(-0.5, G - 0.5)
            ax.set_ylim(-0.5, G - 0.5)
            ax.set_xticks(range(0, G, 5))
            ax.set_yticks(range(0, G, 5))
            ax.grid(True, lw=0.3)
            ax.set_aspect("equal")
            ax.set_title(f"{TIMES[t]}, plane {name}: {k} / {(2 * G - 1) ** 2}", fontsize=9)
    fig.suptitle(f"{prob.name}: occupied cells of the best solution (N = {prob.N}, grid {G}x{G})")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def rounds_figure(prob, path):
    log = ROOT / "results" / prob.name / "rounds_log.csv"
    if not log.exists():
        return False
    seeds = {}
    with open(log, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            seeds.setdefault(row["seed"], []).append((int(row["round"]), float(row["score"])))
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for s, pts in sorted(seeds.items()):
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1, label=f"seed {s}")
    ax.set_xlabel("continuous round")
    ax.set_ylabel("score (higher is better)")
    ax.set_title(f"{prob.name}: score per seed and round")
    ax.grid(True, lw=0.3)
    if len(seeds) <= 10:
        ax.legend(fontsize=7)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    names = sys.argv[1:] or ["tiny", "dro", "halo"]
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    for name in names:
        prob = load(name)
        d = json.load(open(ROOT / "results" / name / "best_solution_final.json"))
        x = np.array(d["x"])
        formation_figure(prob, x, out / f"{name}_formation.png")
        has_log = rounds_figure(prob, out / f"{name}_rounds.png")
        print(name, "formation figure written", "+ rounds figure" if has_log else "(no rounds_log.csv, rounds figure skipped)")


if __name__ == "__main__":
    main()