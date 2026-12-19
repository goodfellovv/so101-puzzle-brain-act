"""Generate temporary release demonstrations and test in cluttered training scenes."""

import numpy as np

from expert.expert import AssemblyExpert
from pixel_layout import sample
from sim import CUBES, Sim
from task import Goal, top_face
from training.domain_space import place
from training.neural_destinations import SPOTS, drop_targets
from training.neural_options import test
from training.rollin import diagnostics, step


def labels(q, target, home):
    full = place(q, target, home)
    return full[:156]


def scenes(seed):
    for i in range(10000):
        p, f, a = sample(seed, i)
        near = np.abs(p - [0.24, 0]).max(1)
        if (near < 0.073).sum() < 2:
            continue
        c = near.argmin()
        safe = np.linalg.norm(p[:, None] - SPOTS, axis=-1).min(0)
        if safe.max() < 0.07:
            continue
        yield i, p, f, a, c, safe.argmax()


def run():
    s = Sim(render=False, light_render=True)
    t = drop_targets()
    held = success = 0
    history = []
    try:
        for i, (_, p, f, a, c, j) in enumerate(scenes(3863096)):
            test(s, p, f, a, c, False)
            if diagnostics(s, c)[3]:
                e = AssemblyExpert(s, Goal(c, 0, 0, c))
                held += 1
                before = np.array([s.data.body(n).xpos.copy() for n in CUBES])
                y = labels(s.data.qpos[:6].copy(), t[j], e.home)
                # The demonstration starts with the hand carrying the cube.
                y[:91, 5] = t[j][69, 5]
                step(s, y)
                b = s.data.body(CUBES[c])
                d = np.linalg.norm(b.xpos[:2] - SPOTS[j]) * 1000
                shift = (
                    max(
                        np.linalg.norm(s.data.body(n).xpos - before[k])
                        for k, n in enumerate(CUBES)
                        if c != k
                    )
                    * 1000
                )
                good = d <= 12 and top_face(b) == f[c] and shift <= 3
                history.append((j, d, shift, good))
                success += int(good)
            if i % 20 == 19:
                print("n", i + 1, "held", held, "parked", success, flush=True)
            if i == 79:
                break
        for j in range(4):
            group = np.array([row[1:] for row in history if row[0] == j])
            if len(group):
                print(
                    "spot",
                    j,
                    "count",
                    len(group),
                    "good",
                    int(group[:, -1].sum()),
                    "median",
                    group[:, 0].round(2).tolist(),
                    flush=True,
                )
    finally:
        s.close()


if __name__ == "__main__":
    run()
