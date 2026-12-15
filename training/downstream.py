"""Fit downstream action decoders and probe them in isolation on achieved holds."""

from collections import defaultdict
from itertools import islice

import numpy as np

from expert.expert import set_state
from expert.kinematics import has_grasp
from sim import CUBES, Sim
from task import COMMANDS, GOALS, Goal, score
from training.demonstrations import clean
from training.fit_motors import decode, regress


def fit():
    data = defaultdict(list)
    for episode in islice(clean(), 4, None):
        for t, skill, c in episode["steps"]:
            a = episode["a"][t:]
            if skill == 1 and abs(a[112, 4] + 1.52) < 0.06:
                g = round(a[395, 4] / 1.57)
                data["turn", g].append((episode["q"][t, 4], a[:396]))
            if skill == 2:
                g = round(a[88, 4] / 1.57)
                data[c, g].append((episode["q"][t, 4], a[:168]))
    w = {}
    for (m, g), pairs in data.items():
        x, y = map(np.array, zip(*pairs))
        print(m, g, len(x), x.min(), x.max())
        a = regress(x[:, None], y, reg=0.5)
        if m == "turn":
            # the hand is empty after release; learn a common regrasp distribution
            a[1:, 225:] = 0
            a[0, 225:] = np.median(y[:, 225:], axis=0)
        w[f"{m}_{g}"] = a
    return w


def probe(s, w):
    hits = [0, 0]
    totals = [0, 0]
    for e in islice(clean(), 4):
        s.reset(e["key"])
        set_state(s, e["initial"])
        for t, k, c in e["steps"][:-1]:
            n = (171, 396, 168)[k]
            a = e["a"][t : t + n]
            if k in (1, 2) and (k == 2 or abs(a[112, 4] + 1.52) < 0.06):
                from expert.expert import get_state

                state = get_state(s)
                g = round(a[395 if k == 1 else 88, 4] / 1.57)
                pred = decode(w[f"{'turn' if k == 1 else c}_{g}"], [s.data.qpos[4]])
                for u in pred:
                    s.step(u, render=False)
                cube = s.data.body(CUBES[c])
                if k == 2:
                    fruit = list(COMMANDS)[list(COMMANDS.values()).index(e["command"])]
                    result = score(s, Goal(*GOALS[fruit][c], c))
                    ok = result["success"]
                    print(
                        "place",
                        c,
                        g,
                        ok,
                        round(result["center_error_mm"], 2),
                        round(result["yaw_error_deg"], 2),
                    )
                else:
                    ref = e["q"][t + n, 9 + c * 7 : 13 + c * 7]
                    err = np.arccos(np.clip(abs(cube.xquat @ ref), 0, 1)) * 360 / np.pi
                    ok = has_grasp(s, cube) and cube.xpos[2] > 0.05 and err < 10
                    print("turn", g, ok, round(err, 2))
                hits[k - 1] += int(ok)
                totals[k - 1] += 1
                set_state(s, state)
            for u in a:
                s.step(u, render=False)
    print("turn place", hits, totals)


if __name__ == "__main__":
    w = fit()
    w.update(dict(np.load("checkpoints/M02.npz")))
    np.savez("checkpoints/M02-all.npz", **w)
    s = Sim(render=False)
    probe(s, w)
    s.close()
