"""Paired physical interventions in training scenes to estimate destination quality."""

from pathlib import Path

import mujoco
import numpy as np

from floating_scene import remove_tape
from sim import CELL_CENTERS, CUBES, Sim
from training.float_calibration import features
from training.float_dynamics import states
from training.float_teacher import BOUNDS, Demonstrations, demos, populate
from training.rollin import diagnostics

DATA = Path("data/float")


def neighbors(s, state, c, site, jitter):
    populate(s, state, c, site)
    for i in range(c):
        q = s.data.joint(CUBES[i] + "_free").qpos
        q[:2] += jitter[i, :2] * 0.001
        q[3:] = [np.cos(jitter[i, 2] / 2), 0, 0, np.sin(jitter[i, 2] / 2)]
    mujoco.mj_forward(s.model, s.data)


def edge_basis(points):
    x, y = ((points - BOUNDS.mean(0)) / (np.ptp(BOUNDS, 0) / 2)).T
    return np.stack(
        [
            np.ones_like(x),
            x,
            y,
            x * y,
            x * x,
            y * y,
            x * y * y,
            x * x * y,
            x * x * y * y,
        ],
        1,
    )


def labels():
    data = np.load(DATA / "workspace.npy")
    weights = np.zeros((36, 9, 2))
    for code in np.unique(data[:, 1].astype(int)):
        subset = data[data[:, 1] == code]
        target = np.sign(CELL_CENTERS[code // 9]) * 0.52
        center = np.median(subset[:, -2:].reshape(-1, 9, 2), axis=0)
        delta = np.clip(target - center, -2.4, 2.4)
        if code in {20, 23, 26, 32}:
            delta[:, 1] = np.clip(delta[:, 1], -0.36, 0.14)
        if code == 29:
            delta[:, 1] = -1.13
            delta[:, 0] = 0
        A = edge_basis(subset[:9, 3:5])
        weights[code] = np.linalg.solve(
            A.T @ A + np.diag([0.8, 0.8, 0.8, 0.45, 0.5, 0.5, 0.42, 0.42, 0.48]),
            A.T @ delta,
        )
    np.save(DATA / "edge_labels.npy", weights)
    return weights


def sample(refit=False):
    rng = np.random.default_rng(3587256)
    points = np.stack(np.meshgrid(*[np.linspace(*p, 3) for p in BOUNDS.T]), -1).reshape(
        -1, 2
    )
    s = Sim(render=False, light_render=True)
    remove_tape(s)
    solver = Demonstrations()
    versions = demos()
    coef = np.load(DATA / "revised.npy")
    rows = []
    learned = labels() if refit else None
    try:
        for i, version in enumerate(versions):
            if version[0, 90, 3] < 1:
                continue
            c = i // 9
            cases = [
                state for j, last, state in states() if j * 9 + last * 3 == i // 3 * 3
            ]
            for k in rng.choice(len(cases), 3, replace=False):
                state = cases[k]
                populate(s, state, c, points[0])
                d, _, _, held = diagnostics(s, c)
                if not held:
                    continue
                estimate = d[1] + rng.normal(0, 0.27)
                jitter = rng.normal(size=(4, 3)) * [0.35, 0.35, 0.012]
                jitter[:, :2] += np.sign(CELL_CENTERS) * 0.46
                shift = features(points, np.full(len(points), estimate)) @ coef[i]
                if refit:
                    shift += edge_basis(points) @ learned[i]
                base = version[0] + estimate * version[1]
                moves = solver.targets(
                    np.tile(base, (len(points), 1, 1)), points + shift / 1000
                )
                for j, (point, move) in enumerate(zip(points, moves)):
                    neighbors(s, state, c, point, jitter)
                    for cmd in np.clip(move[:109], *s.model.actuator_ctrlrange.T):
                        s.step(cmd, render=False, telemetry=False)
                    diff = (
                        s.data.body(CUBES[c]).xpos[:2] - point - CELL_CENTERS[c]
                    ) * 1000
                    rows.append(np.r_[j, i, k, point, estimate, d[1], diff])
            np.save(
                DATA / ("edge_fit.npy" if refit else "workspace.npy"), np.stack(rows)
            )
            print("movement", i, "count", len(rows), flush=True)
    finally:
        s.close()
    report(np.stack(rows))


def report(data):
    error = np.linalg.norm(data[:, -2:], axis=1)
    print(
        "total",
        len(data),
        "within tolerance",
        int((error <= 2).sum()),
        "fraction",
        np.mean(error <= 2),
    )
    for j in range(9):
        idx = data[:, 0] == j
        diff = error[idx]
        print(
            "site",
            j,
            "xy",
            data[idx][0, 3:5],
            "ok",
            np.sum(diff <= 2),
            len(diff),
            "median/95",
            np.percentile(diff, [50, 95]).round(2),
            flush=True,
        )


if __name__ == "__main__":
    import sys

    sample("--refit" in sys.argv)
