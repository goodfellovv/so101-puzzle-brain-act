"""Generate offline approach labels in radial coordinates for continuous pick ACT."""

import numpy as np

from expert.expert import AssemblyExpert
from sim import Sim
from task import Goal
from training.fit_motors import joint_labels, pick_label

MODES = [
    (0.093, 0.150, -1, False),
    (0.093, 0.150, 1, False),
    (0.14, 0.237, 0, False),
    (0.222, 0.284, 0, True),
]


def raised_pick(e, mode, r, theta, b, raised):
    _, _, h, far = MODES[mode]
    axis = np.array([np.cos(theta), np.sin(theta)])
    xy = e.pivot + r * axis
    a = pick_label(e, xy, theta + b, h, far)
    if a is None or not raised or mode != 0:
        return a
    up = e.ik(
        np.r_[e.pivot + 0.133 * axis, 0.083],
        None,
        a[90, -1],
        pitch=np.pi / 2 - 0.06,
        roll=a[90, 4],
    )
    if up is None:
        return None
    a[91:112] = joint_labels(a[90], (up, 10), (a[111], 11))
    return a


def collect(raised=False):
    s = Sim(render=False)
    s.reset("scatter_0")
    e = AssemblyExpert(s, Goal(0, 0, 0, 0))
    for mode, (lo, hi, _h, _far) in enumerate(MODES):
        if raised and mode != 0:
            continue
        x = []
        y = []
        bad = []
        for r in np.linspace(lo, hi, 25):
            for b in np.linspace(-np.pi / 4, np.pi / 4, 23):
                a = raised_pick(e, mode, r, 0, b, raised)
                if a is None:
                    bad.append([r, b])
                    continue
                x.append([r, 0, b])
                y.append(a[:145])
        print("mode", mode, "valid", len(x), "misses", len(bad))
        if bad:
            print("miss bounds", np.min(bad, 0), np.max(bad, 0))
        name = "raised" if raised else "pick"
        np.savez_compressed(f"data/vla3/{name}{mode}.npz", x=x, y=y, bad=bad)
    s.close()


if __name__ == "__main__":
    import sys

    collect("--raised" in sys.argv)
