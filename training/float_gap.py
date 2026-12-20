"""Refit placement demonstration labels to the distribution of earlier decisions."""

import sys

import numpy as np

from floating_scene import remove_tape
from sim import CELL_CENTERS, FACE_NORMALS, FACE_RIGHT, Sim
from task import yaw_of
from training.float_calibration import features
from training.float_data import DATA
from training.float_dynamics import states
from training.float_teacher import BOUNDS, Demonstrations, demos, measure
from training.float_workspace import edge_basis, neighbors
from training.rollin import diagnostics


def collect(worker):
    target = np.load(DATA / "decisions37.npy")
    signs = np.sign(CELL_CENTERS)
    keys = [
        key
        for key in np.unique(target[:, 4]).astype(int)
        if (
            np.median(target[target[:, 4] == key, 10:12], 0) * signs[key // 9] < 0
        ).any()
    ]
    assert keys == [32]
    code = keys[0]
    c = code // 9
    pool = [target[(target[:, 0] == i) & (target[:, -1] == 1)] for i in range(c)]
    sites = np.load(DATA / "pair_sites.npy")[:, 0]
    options = np.array(
        [[0, 0]]
        + [[dx, dy] for dx in (0, -0.32, 0.32) for dy in (-0.35, -0.65, -0.95, -1.25)]
    )
    cases = [s for j, last, s in states() if j * 9 + last * 3 == (code // 3) * 3]
    s = Sim(render=False, light_render=True)
    solver = Demonstrations()
    remove_tape(s)
    version = demos()[code]
    coef = np.load(DATA / "revised.npy")[code]
    extra = np.load(DATA / "edge_labels.npy")[code]
    records = []
    try:
        for i in range(worker, 48, 2):
            rng = np.random.default_rng([782649, i])
            xy = sites[rng.integers(len(sites))]
            state = cases[i % len(cases)]
            prev = np.stack([z[rng.integers(len(z)), 10:13] for z in pool])
            prev[:, 2] = np.deg2rad(prev[:, 2]) * rng.choice([-1, 1], c)
            neighbors(s, state, c, xy, prev)
            d, _, r, held = diagnostics(s, c)
            assert held
            shift = d[1] + rng.normal(0, 0.27)
            face = int(np.argmax(FACE_NORMALS @ r[2]))
            yaw = (code % 3 - 1) * np.pi / 2 + yaw_of(r @ FACE_RIGHT[face])
            bias = features(xy[None], np.array([shift])) @ coef
            bias += (edge_basis(xy[None]) @ extra) * (
                0.08 + 0.92 * (xy[1] / BOUNDS[1, 1]) ** 2
            )
            base = version[0] + shift * version[1]
            moves = solver.targets(
                np.tile(base, (len(options), 1, 1)), xy + (bias + options) / 1000
            )
            for k, cmd in enumerate(moves):
                neighbors(s, state, c, xy, prev)
                for action in np.clip(cmd[:113], *s.model.actuator_ctrlrange.T):
                    s.step(action, render=False, telemetry=False)
                hit, stats = measure(s, c, xy, face, yaw)
                good = all(measure(s, j, xy, 0, 0)[0] for j in range(c))
                records.append(
                    np.r_[
                        code,
                        i,
                        k,
                        *xy,
                        *options[k],
                        shift,
                        *stats,
                        hit,
                        good,
                        hit and good,
                    ]
                )
            if len(records) % 78 == 0:
                np.save(DATA / f"gap{worker}.npy", np.stack(records))
                print("trials", len(records), flush=True)
    finally:
        s.close()


def report():
    x = np.vstack([np.load(DATA / f"gap{i}.npy") for i in (0, 1)]).reshape(48, 13, -1)
    np.save(DATA / "gap_examples.npy", x)
    count = x[:, :, -1].sum(0)
    error = np.maximum(np.linalg.norm(x[:, :, 8:10], axis=-1) / 2, x[:, :, 10] / 5)
    q = np.percentile(error, 90, axis=0)
    best = int(np.argmax(count - 0.7 * q - 0.25 * np.minimum(error, 2).mean(0)))
    print(
        "counts",
        count.astype(int),
        "p90",
        q.round(3),
        "best",
        best,
        "delta mm",
        x[0, best, 5:7],
        flush=True,
    )
    if count[best] >= count[0] + 2 or (
        count[best] >= count[0] and q[best] < q[0] * 0.90
    ):
        move = np.zeros((36, 2))
        move[int(x[0, best, 0])] = x[0, best, 5:7]
        np.save(DATA / "gap.npy", move)


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        collect(int(sys.argv[1]))
