"""Revised training station locations. No coordinates are input to a controller."""

import numpy as np

from expert.expert import AssemblyExpert
from sim import Sim
from task import Goal
from training.fit_motors import pick_label

SPOTS = np.array([[0.128, -0.119], [0.128, 0.119], [0.233, -0.119], [0.233, 0.119]])


def drop_targets():
    s = Sim(render=False)
    s.reset("scatter_0")
    e = AssemblyExpert(s, Goal(0, 0, 0, 0))
    targets = []
    try:
        for xy in SPOTS:
            theta = np.arctan2(*(xy - e.pivot)[::-1])
            target = pick_label(e, xy, theta, 0, False)
            if target is None:
                raise ValueError(f"No demonstration for {xy}")
            targets.append(target)
    finally:
        s.close()
    return targets


if __name__ == "__main__":
    from pixel_layout import sample
    from training.neural_blockage import SPOTS as baseline

    p = np.stack([sample(563402, i)[0] for i in range(2000)])
    for a in [baseline, SPOTS]:
        d = np.linalg.norm(p[:, :, None] - a, axis=-1).min(1)
        print(
            (d.max(1) < 0.065).sum(),
            np.quantile(d.max(1), [0, 0.01, 0.05, 0.1, 0.25, 0.5]),
        )
