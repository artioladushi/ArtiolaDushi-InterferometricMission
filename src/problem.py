"""Loads one of the three ESA instances and exposes the numbers the search code needs.

    from problem import load
    prob = load("tiny")        # or "dro" / "halo"
    prob.udp, prob.N, prob.G, prob.f, prob.ceiling, prob.outdir("fast")
"""
import importlib
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULES = {"halo": "problems.halo", "dro": "problems.dro", "tiny": "problems.tiny"}


class Problem:
    def __init__(self, name, udp):
        self.name = name
        self.udp = udp
        self.N = udp.n_sat                    # number of satellites
        self.G = udp.grid_size                # grid is G x G (x G)
        self.f = udp.inflation_factor
        w = 2 * self.G - 1                    # width of the autocorrelation
        self.WW = w * w
        # per plane at most N*(N-1) non-zero displacements plus the zero one, and never more than WW
        self.ceiling = 3 * min(self.N * (self.N - 1) + 1, self.WW) / self.WW

    def outdir(self, sub=""):
        d = ROOT / "results" / self.name / sub
        d.mkdir(parents=True, exist_ok=True)
        return d


def load(name):
    if name not in MODULES:
        raise SystemExit(f"unknown problem '{name}'; choose one of: {', '.join(MODULES)}")
    try:
        module = importlib.import_module(MODULES[name])
    except ModuleNotFoundError as e:
        if e.name in (MODULES[name], "problems"):
            raise SystemExit(f"src/problems/{name}.py is missing: copy the ESA problem file there "
                             "(halo = golomb_hard.py, dro = golomb_medium.py, tiny = golomb_simple.py)")
        raise
    return Problem(name, module.udp)