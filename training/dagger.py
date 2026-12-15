"""Query the training expert on states reached by frozen motor policies."""

import numpy as np

from expert.expert import AssemblyExpert, ExpertFailure, set_state
from sim import CUBES, FACE_NORMALS, Sim
from task import Goal
from training.rollin import diagnostics


def collect(s, source="roll"):
    labels = []
    for part in (0, 8):
        f = np.load(f"data/{source}{part}.npz")
        for (m, a, b), state in zip(f["meta"], f["states"]):
            c = m % 4
            set_state(s, state)
            d, r, R, _ok = diagnostics(s, c)
            face = int(np.argmax(FACE_NORMALS @ R[1]))
            expert = AssemblyExpert(s, Goal(c, face, 0, c))
            q = s.data.qpos[:6].copy()
            try:
                expert.flip(face)
            except ExpertFailure as err:
                print("rejected", m, a, b, err)
                continue
            cube = s.data.body(CUBES[c])
            print(
                m,
                a,
                b,
                "roll",
                round(q[4], 2),
                "d",
                d.round(2),
                "landing",
                (cube.xpos[:2] * 1000).round(2),
            )
            labels.append(
                (
                    np.r_[m, a, b, q, d, r[:, 2]],
                    np.array(expert.commands),
                    cube.xpos.copy(),
                )
            )
            if len(labels) % 16 == 0:
                save(labels, source)
    save(labels, source)


def save(labels, source):
    x, y, pos = zip(*labels)
    np.savez("data/" + source + "-dagger.npz", x=x, y=y, pos=pos)


if __name__ == "__main__":
    s = Sim(render=False)
    collect(s)
    s.close()
