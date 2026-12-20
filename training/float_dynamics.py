"""Diagnostic labels only. Compare isolated and partially assembled drops."""

from pathlib import Path

import mujoco
import numpy as np

from floating_scene import remove_tape
from sim import CELL_CENTERS, CUBES, Sim
from training.float_teacher import Demonstrations, demos, populate
from training.rollin import diagnostics

DATA = Path("data/float")


def states():
    for part in (0, 8):
        f = np.load(f"data/D04{part}.npz")
        for (key, g, h), state in zip(f["meta"], f["states"], strict=True):
            if g == 9:
                continue
            yield int(key % 4), int((g if h == 9 else h) + 1), state


def test(s, state, site, c, act, neighbors, debug=False):
    populate(s, state, c, site)
    if not neighbors:
        for i, k in enumerate(CUBES):
            if i != c:
                s.data.joint(k + "_free").qpos[:2] = [0.45, 0.09 * i]
        mujoco.mj_forward(s.model, s.data)
    obj = s.data.body(CUBES[c])
    history = []
    for i, cmd in enumerate(np.clip(act, *s.model.actuator_ctrlrange.T)):
        s.step(cmd, render=False, telemetry=False)
        if i in (84, 92, 95, 98, 101, 104, 121, 155):
            history.append(
                np.r_[obj.xpos[:2] - site - CELL_CENTERS[c], obj.xpos[2]] * 1000
            )
    if debug:
        print("path", np.round(history, 2).tolist(), flush=True)
    return np.stack(history)


def run():
    x = np.load(DATA / "release.npy")
    s = Sim(render=False, light_render=True)
    remove_tape(s)
    solver = Demonstrations()
    versions = demos()
    results = []
    for code in (12, 14, 30, 32, 1, 7, 9, 13):
        j = 0
        for c, last, state in states():
            if c * 9 + last * 3 != code // 3 * 3:
                continue
            row = x[x[:, 0] == code][j]
            site = row[2:4]
            populate(s, state, c, site)
            d, _, _, held = diagnostics(s, c)
            if not held:
                continue
            version = versions[code]
            print(
                "case",
                code,
                j,
                site.round(3),
                np.round([d[1], row[4], row[5]], 2),
                flush=True,
            )
            out = []
            for estimate in [row[5], d[1]]:
                action = solver.targets(
                    (version[0] + estimate * version[1])[None], site[None]
                )[0]
                for neighbor in (True, False):
                    pos = test(
                        s,
                        state,
                        site,
                        c,
                        action,
                        neighbor,
                        j == 0 and estimate == row[5],
                    )
                    out.append(np.linalg.norm(pos[-1, :2]))
            print("errors", np.round(out, 2), flush=True)
            results.append(out)
            j += 1
            if j == 2:
                break
    print(
        ">5mm",
        np.sum(np.stack(results) > 5, 0),
        "<=2mm",
        np.sum(np.stack(results) <= 2, 0),
        flush=True,
    )
    s.close()


if __name__ == "__main__":
    run()
