"""Refit demonstration positions to measured landing outcomes on unmarked training tables."""

from pathlib import Path

import numpy as np

from floating_scene import remove_tape
from sim import Sim
from training.float_dynamics import states, test
from training.float_teacher import BOUNDS, Demonstrations, demos, populate
from training.rollin import diagnostics

DATA = Path("data/float")


def features(site, shift):
    return np.c_[
        np.ones(len(site)), (site[:, 0] - 0.204) / 0.016, site[:, 1] / 0.086, shift
    ]


def run():
    rng = np.random.default_rng(86425)
    s = Sim(render=False, light_render=True)
    remove_tape(s)
    solver = Demonstrations()
    versions = demos()
    result = np.zeros((36, 4, 2))
    rows = []
    for i, version in enumerate(versions):
        if version[0, 90, 3] < 1:
            continue
        obs = []
        cases = [state for c, last, state in states() if c * 9 + last * 3 == i // 3 * 3]
        c = i // 9
        for k in range(12):
            state = cases[k % len(cases)]
            site = rng.uniform(*BOUNDS)
            populate(s, state, c, site)
            d, _, _, held = diagnostics(s, c)
            if not held:
                continue
            action = solver.targets((version[0] + d[1] * version[1])[None], site[None])[
                0
            ]
            hist = test(s, state, site, c, action, False)
            obs.append(np.r_[site, d[1], hist[1, :2], hist[-1, :2]])
            rows.append(np.r_[i, obs[-1]])
        obs = np.stack(obs)
        desired = np.array([1 if c % 2 else -1, 1 if c < 2 else -1]) * 0.57
        residual = desired - (obs[:, 3:5] * 0.18 + obs[:, 5:7] * 0.82)
        a = features(obs[:, :2], obs[:, 2])
        result[i] = np.linalg.solve(
            a.T @ a + np.diag([0.04, 1.8, 0.42, 1.2]), a.T @ residual
        )
        print(
            i,
            "offset",
            result[i, 0].round(2),
            "spread",
            np.std(residual - a @ result[i], axis=0).round(2),
            flush=True,
        )
        np.save(DATA / "calibration.npy", result)
    np.save(DATA / "calibration_examples.npy", np.stack(rows))
    s.close()


if __name__ == "__main__":
    run()
