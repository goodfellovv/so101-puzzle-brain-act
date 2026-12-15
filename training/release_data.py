"""DAgger labels from actual policy holds; counterfactual picture rotations."""

import sys

import numpy as np

from expert.expert import AssemblyExpert, ExpertFailure, set_state
from sim import CUBES, FACE_NORMALS, FACE_RIGHT, Sim
from task import Goal, cell_xy, score, yaw_of
from training.rollin import diagnostics


def label(s, m, state, h):
    c = m % 4
    set_state(s, state)
    d, r, R, _ok = diagnostics(s, c)
    face = int(np.argmax(FACE_NORMALS @ R[2]))
    desired = h * np.pi / 2 + yaw_of(R @ FACE_RIGHT[face])
    goal = Goal(c, face, desired, c)
    finished = [Goal(i, 0, 0, i) for i in range(c)]
    e = AssemblyExpert(s, goal, finished)
    e.place()
    result = score(s, goal)
    if not result["success"]:
        raise ExpertFailure("placement failed")
    err = 1000 * (s.data.body(CUBES[c]).xpos[:2] - cell_xy(s, c))
    return np.array(e.commands), np.r_[
        d, r[:, 2], r[1, 0], err, result["yaw_error_deg"]
    ]


def collect(s, part):
    f = np.load(f"data/D04{part}.npz")
    labels = []
    for j, ((m, a, b), state) in enumerate(zip(f["meta"], f["states"])):
        for h in (0, -1, 1):
            try:
                y, t = label(s, m, state, h)
            except ExpertFailure as err:
                print(j, m, h, "reject", str(err)[:80])
                continue
            assert len(y) == 168
            print(j, m, h, "ok", t[-3:].round(3))
            labels.append((np.r_[j, m, a, b, h, t], y))
        if j % 5 == 4:
            save(labels, part)
    save(labels, part)


def save(labels, part):
    x, y = zip(*labels)
    np.savez(f"data/place{part}.npz", x=x, y=y)


if __name__ == "__main__":
    s = Sim(render=False)
    collect(s, int(sys.argv[1]))
    s.close()
