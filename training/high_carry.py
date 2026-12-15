"""Alternative curriculum for near pickups with assembled neighbors."""

import numpy as np

from expert.expert import AssemblyExpert
from sim import CUBES, Sim
from task import Goal, cell_xy
from training.fit_motors import decode, joint_labels, pick_label, regress
from training.rollin import diagnostics, initialize, step


def train(s, w):
    s.reset("scatter_3")
    e = AssemblyExpert(s, Goal(3, 0, 0, 3))
    rng = np.random.default_rng(59115)
    ys = []
    xs = []
    for x in rng.uniform(-1, 1, (110, 3)):
        xy = w["centers"][15] + 0.0085 * x[:2]
        a = pick_label(e, xy, 0.145 * x[2], -1, False)
        if a is None:
            continue
        up = e.ik(
            np.r_[0.17, xy[1], 0.083],
            None,
            a[90, -1],
            pitch=np.pi / 2 - 0.06,
            roll=a[90, 4],
        )
        if up is None:
            continue
        a[91:112] = joint_labels(a[90], (up, 10), (a[111], 11))
        ys.append(a)
        xs.append(x)
    print("fit", len(xs))
    np.savez_compressed("data/grips/raised.npz", x=xs, y=ys)
    w["pick"][15] = regress(xs, ys)
    return w


if __name__ == "__main__":
    s = Sim(render=False)
    w = train(s, dict(np.load("checkpoints/D04.npz")))
    np.savez("checkpoints/H07.npz", **w)
    rng = np.random.default_rng(82707)
    for i in range(16):
        xy, yaw = initialize(s, 15, rng)
        step(
            s,
            decode(w["pick"][15], np.r_[(xy - w["centers"][15]) / 0.0085, yaw / 0.145]),
        )
        delta = max(
            np.linalg.norm(s.data.body(n).xpos[:2] - cell_xy(s, j)) * 1000
            for j, n in enumerate(CUBES[:3])
        )
        d, _, _, ok = diagnostics(s, 3)
        print(i, ok, delta, d)
    s.close()
