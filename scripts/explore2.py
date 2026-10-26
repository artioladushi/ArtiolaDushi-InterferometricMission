import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import numpy as np
from udp_halo import udp

rng = np.random.default_rng(0)
f = udp.inflation_factor
S1, S2 = udp.stms[1], udp.stms[2]
A1, B1 = S1[:3, :3], S1[:3, 3:]
A2, B2 = S2[:3, :3], S2[:3, 3:]
print("cond(B1) =", np.linalg.cond(B1))

n = 200000
p0 = rng.uniform(-1, 1, (n, 3))          # positions at t0
q1 = rng.uniform(-1, 1, (n, 3))          # wanted (scaled) positions at t1
v0 = (f * q1 - p0 @ A1.T) @ np.linalg.inv(B1).T    # velocity that gets there
q2 = (p0 @ A2.T + v0 @ B2.T) / f         # resulting (scaled) positions at t2

ok_v = np.abs(v0).max(axis=1) <= 10
ok_2 = np.abs(q2).max(axis=1) < 1
print("velocity within bounds:", ok_v.mean())
print("inside at t2:", ok_2.mean())
print("usable (both):", (ok_v & ok_2).mean())