import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import json, sys
import numpy as np
from udp_halo import udp

lb, ub = udp.get_bounds()
for name in sys.argv[1:]:
    d = json.load(open(name))
    x = np.array(d["x"])
    print(name, "| length", len(x),
          "| official", -udp.fitness(x)[0],
          "| saved", d["score"],
          "| in bounds", bool(np.all(x >= lb) and np.all(x <= ub)))