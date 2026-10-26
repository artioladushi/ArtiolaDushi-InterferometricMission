import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import numpy as np
from udp_halo import udp

lb, ub = udp.get_bounds()
x = np.random.uniform(lb, ub)
print(len(x))
print(udp.fitness(x))
for k, stm in enumerate(udp.stms):
    print(k, np.linalg.svd(stm[:3, :], compute_uv=False))