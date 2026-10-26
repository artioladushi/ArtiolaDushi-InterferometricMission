import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import numpy as np
from udp_halo import udp

rng = np.random.default_rng(0)
n = 200000

# one satellite state = [dx, dy, dz, dvx, dvy, dvz], within the problem's bounds
lo = np.array([-1.0] * 3 + [-10.0] * 3)
S = rng.uniform(lo, -lo, size=(n, 6))

p0 = S[:, :3]
p1 = (S @ udp.stms[1][:3, :].T) / udp.inflation_factor
p2 = (S @ udp.stms[2][:3, :].T) / udp.inflation_factor

def inside(p):
    return np.abs(p).max(axis=1) < 1

ok0, ok1, ok2 = inside(p0), inside(p1), inside(p2)
print("inside at t0, t1, t2:", ok0.mean(), ok1.mean(), ok2.mean())
print("inside at all three:", (ok0 & ok1 & ok2).mean())