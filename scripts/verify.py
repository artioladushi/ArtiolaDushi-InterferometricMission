import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))
import json
import numpy as np
from problem import load

# usage: python scripts/verify.py <problem> <file.json> [more files...]
prob = load(sys.argv[1])
udp = prob.udp
lb, ub = udp.get_bounds()
for name in sys.argv[2:]:
    d = json.load(open(name))
    x = np.array(d["x"])
    official = -udp.fitness(x)[0]
    print(name, "| length", len(x),
          "| official", official,
          "| saved", d["score"],
          "| distinct baselines k =", round(official * prob.WW),
          "| in bounds", bool(np.all(x >= lb) and np.all(x <= ub)))
print("ceiling for", prob.name, "=", prob.ceiling)