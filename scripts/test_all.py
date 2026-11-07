import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import json
import time
import numpy as np
from problem import load, ROOT
from evaluator import make_pool, score, build_x, to_cells, fill_factor
from fast_search import search_from_pool
from cont_search import refine_continuous
 
# usage: python scripts/test_all.py [--quick] [--no-expected]
#   --quick        skip the (slower) short searches, only check configuration, evaluator and saved solutions
#   --no-expected  do not require the known final scores (used when testing on other data)
quick = "--quick" in sys.argv
check_expected = "--no-expected" not in sys.argv
 
INFLATION = 1.23
# Facts from the ESA problem pages (size, leaderboard as displayed, rounded to 3 decimals) + our verified result
SPEC = {
    "tiny": {"N": 5, "G": 11, "expected_k": 63,
             "board": [("tristan", .143), ("fcmaes", .143), ("Team HRI", .143), ("theEs", .143),
                       ("ArgotecR&D", .143), ("Spacekangaroos", .143), ("jesus.garciaarm", .143)]},
    "dro": {"N": 40, "G": 21, "expected_k": 3227,
            "board": [("fcmaes", 1.923), ("Team HRI", 1.922), ("Spacekangaroos", 1.920), ("theEs", 1.915),
                      ("ArgotecR&D", 1.911), ("tristan", 1.738), ("jesus.garciaarm", 0.932)]},
    "halo": {"N": 40, "G": 21, "expected_k": 2649,
             "board": [("ArgotecR&D", 1.596), ("Team HRI", 1.595), ("fcmaes", 1.570), ("theEs", 1.568),
                       ("Spacekangaroos", 1.563)]},
}
 
rows = []      # (problem, test, ok, detail)
summary = []   # per problem, for results/summary.md
 
 
def record(problem, test, ok, detail=""):
    rows.append((problem, test, bool(ok), detail))
 
 
def my_score(prob, x):
    """Independent re-computation of the objective from a decision vector (no udp.fitness involved)."""
    N, G = prob.N, prob.G
    p0 = x[:3 * N].reshape(3, N).T
    v0 = x[3 * N:].reshape(3, N).T
    positions = [p0] + [(p0 @ S[:3, :3].T + v0 @ S[:3, 3:].T) / prob.f for S in prob.udp.stms[1:3]]
    vals = []
    for P in positions:
        inside = np.all(np.abs(P) < 1, axis=1)
        vals.append(fill_factor(to_cells(P[inside], G), G))
    return min(vals)
 
 
def min_margin(prob, x):
    """Smallest distance (in scaled position units) of any satellite coordinate to a grid-cell boundary or to the
    edge of the allowed box, at the three observations. A tiny margin would make the score fragile: another machine
    could round a coordinate into a different cell."""
    N, G = prob.N, prob.G
    p0 = x[:3 * N].reshape(3, N).T
    v0 = x[3 * N:].reshape(3, N).T
    positions = [p0] + [(p0 @ S[:3, :3].T + v0 @ S[:3, 3:].T) / prob.f for S in prob.udp.stms[1:3]]
    best = np.inf
    for P in positions:
        P = P[np.all(np.abs(P) < 1, axis=1)]
        u = P * G / 2 + G // 2                         # cell coordinate before truncation
        k = np.maximum(np.round(u), 1.0)               # boundaries sit at the integers >= 1 (cell 0 covers u < 1)
        d = np.abs(u - k)
        d[u < 0] = np.inf
        best = min(best, float(d.min()) * 2.0 / G, float((1.0 - np.abs(P)).min()))
    return best
 
 
def rank_text(name, sc):
    shown = round(float(sc), 3)
    board = SPEC[name]["board"]
    better = sum(1 for _, s in board if s > shown + 1e-9)
    tied = [t for t, s in board if abs(s - shown) < 1e-9]
    txt = f"{better} teams strictly better (shown {shown:.3f})"
    if tied:
        txt += "; tied with " + ", ".join(tied)
    if tied:
        return txt + f" -> places {better + 1}-{better + 1 + len(tied)} (tied; the board lists ties by submission date)"
    return txt + f" -> place {better + 1}"
 
 
for name in ("tiny", "dro", "halo"):
    spec = SPEC[name]
    print(f"\n######## {name} ########", flush=True)
    t0 = time.time()
    try:
        prob = load(name)
    except SystemExit as e:
        record(name, "load problem file", False, str(e))
        continue
    udp = prob.udp
    WW = prob.WW
    record(name, "load problem file", True, f"N={prob.N}, grid {prob.G}, ceiling {prob.ceiling:.6f}")
 
    # 1) configuration against the website
    ok = (prob.N == spec["N"] and prob.G == spec["G"] and abs(prob.f - INFLATION) < 1e-12
          and len(udp.get_bounds()[0]) == 6 * spec["N"] and udp.n_meas == 3)
    record(name, "configuration = website", ok,
           f"N={prob.N} (web {spec['N']}), grid {prob.G} (web {spec['G']}), inflation {prob.f}, dims {len(udp.get_bounds()[0])}")
 
    # 2) evaluator against the official fitness on random subsets
    rng = np.random.default_rng(1)
    pool = make_pool(udp, 400000, rng)
    m = len(pool["p0"])
    worst = 0.0
    for _ in range(10):
        idx = rng.choice(m, prob.N, replace=False)
        worst = max(worst, abs(-udp.fitness(build_x(pool, idx))[0] - score(pool, idx, prob.G)))
    record(name, "evaluator = official (10 random subsets)", m >= prob.N and worst < 1e-12,
           f"pool {m}, max diff {worst:.1e}")
 
    # 3) saved best solution
    f = ROOT / "results" / name / "best_solution_final.json"
    best_x, best_official = None, None
    if not f.exists():
        record(name, "saved solution", False, f"{f} missing")
    else:
        d = json.load(open(f))
        x = np.array(d["x"])
        lb, ub = udp.get_bounds()
        official = -udp.fitness(x)[0]
        mine = my_score(prob, x)
        k = official * WW
        problems = []
        if len(x) != 6 * prob.N:
            problems.append(f"length {len(x)}")
        if not np.all(np.isfinite(x)):
            problems.append("non-finite values (NaN/inf)")
        if not (np.all(x >= lb) and np.all(x <= ub)):
            problems.append("out of bounds")
        if abs(official - d["score"]) > 1e-12:
            problems.append(f"saved score {d['score']} != official {official}")
        if abs(official - mine) > 1e-12:
            problems.append(f"independent score {mine} != official {official}")
        if abs(k - round(k)) > 1e-6:
            problems.append("score is not a multiple of 1/%d" % WW)
        margin = min_margin(prob, x)
        if margin < 1e-9:
            problems.append(f"fragile: a coordinate is only {margin:.1e} from a cell boundary")
        if check_expected and round(k) < spec["expected_k"]:
            problems.append(f"k={round(k)} below the known {spec['expected_k']}")
        record(name, "saved solution (length, bounds, score)", not problems,
               f"score {official:.10f}, k={round(k)}/{WW}, min margin {margin:.1e}" + ("; " + "; ".join(problems) if problems else ""))
        best_x, best_official = x, official
        summary.append((name, official, round(k), prob.ceiling, rank_text(name, official)))
        print("   ", rank_text(name, official), flush=True)
 
    if quick:
        continue
 
    # 4) short pool search: my score (independent path) must equal the official one
    x1, off1 = search_from_pool(prob, 99, 20000)
    record(name, "short pool search consistent", abs(off1 - my_score(prob, x1)) < 1e-12 and len(x1) == 6 * prob.N,
           f"official {off1:.8f}")
 
    x1b, off1b = search_from_pool(prob, 99, 20000)
    record(name, "deterministic (same seed -> same result)", np.array_equal(x1, x1b), f"{off1:.8f} vs {off1b:.8f}")
 
    # 5) short continuous search from the saved solution: never worse, consistent
    if best_x is not None:
        x2, off2 = refine_continuous(prob, best_x, 99, 20000)
        okc = off2 >= best_official - 1e-12 and abs(off2 - my_score(prob, x2)) < 1e-12
        record(name, "short continuous search consistent", okc, f"start {best_official:.8f} -> {off2:.8f}")
    print(f"   ({time.time() - t0:.0f}s)", flush=True)
 
# ---- report
print("\n" + "=" * 100)
width = max(len(r[1]) for r in rows)
for problem, test, ok, detail in rows:
    print(f"{problem:5s} {'PASS' if ok else 'FAIL'}  {test:<{width}s}  {detail}")
failed = [r for r in rows if not r[2]]
print("=" * 100)
print("ALL TESTS PASSED" if not failed else f"{len(failed)} TEST(S) FAILED")
 
if summary:
    out = ROOT / "results" / "summary.md"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("| Problem | Score | Distinct baselines k | Ceiling | Place on the ESA leaderboard (if submitted) |\n")
        fh.write("|---|---|---|---|---|\n")
        for name, sc, k, ceil, rk in summary:
            fh.write(f"| {name} | {sc:.6f} | {k} | {ceil:.6f} | {rk} |\n")
    print("wrote", out)
sys.exit(1 if failed else 0)