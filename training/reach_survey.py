"""Offline sampling of grasp demonstrations. No policy imports this module."""

import numpy as np

from expert.expert import AssemblyExpert
from sim import Sim
from task import Goal
from training.fit_motors import pick_label

if __name__ == "__main__":
    s = Sim(render=False)
    s.reset("scatter_0")
    e = AssemblyExpert(s, Goal(0, 0, 0, 0))
    print("pivot", e.pivot)
    for r in np.arange(0.045, 0.361, 0.015):
        outcomes = []
        for a in [-0.95, -0.5, 0, 0.5, 0.95]:
            p = e.pivot + np.array([np.cos(a), np.sin(a)]) * r
            for b in [-0.76, 0, 0.76]:
                row = []
                for far in (False, True):
                    v = [pick_label(e, p, a + b, h, far) for h in [0, -1, 1]]
                    row.extend([v[0] is not None, any(x is not None for x in v)])
                outcomes.append(row)
        print(round(r, 3), np.sum(outcomes, axis=0))
    s.close()
