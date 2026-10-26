import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import numpy as np
from udp_halo import udp
from evaluator import make_pool, score, build_x

rng = np.random.default_rng(1)
pool = make_pool(udp, 400000, rng)
m = len(pool["p0"])
print("pool size:", m)

for trial in range(10):
    idx = rng.choice(m, 40, replace=False)
    official = -udp.fitness(build_x(pool, idx))[0]
    mine = score(pool, idx)
    print(f"official {official:.6f}   mine {mine:.6f}   diff {abs(official - mine):.2e}")
    