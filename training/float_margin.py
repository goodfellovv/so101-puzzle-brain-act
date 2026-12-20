"""Fit movement-specific demonstration labels using prior placements from training sequences."""

import numpy as np

from floating_scene import remove_tape
from sim import FACE_NORMALS, FACE_RIGHT, Sim
from task import yaw_of
from training.float_calibration import features
from training.float_data import DATA
from training.float_dynamics import states
from training.float_teacher import BOUNDS, Demonstrations, demos, measure
from training.float_workspace import edge_basis, neighbors
from training.rollin import diagnostics


def learn():
    s = Sim(render=False, light_render=True)
    remove_tape(s)
    solver = Demonstrations()
    versions = demos()
    prior = np.load(DATA / "revised.npy")
    edge = np.load(DATA / "edge_labels.npy")
    records = np.load(DATA / "chains.npy").reshape(-1, 4, 14)
    rng = np.random.default_rng(4138175)
    options = np.array(
        [
            [0, 0],
            [0, -0.36],
            [0, -0.72],
            [0, -1.05],
            [0.45, 0],
            [0.9, 0],
            [0.40, -0.48],
            [0.70, -0.82],
            [-0.32, -0.65],
        ]
    )
    labels = np.zeros((36, 2))
    changes = 0
    logs = []
    try:
        for i in [20, 30, 32]:
            c = i // 9
            moves = options.copy()
            if c == 2:
                moves[:, 0] *= -1
            cases = [
                state for g, last, state in states() if g * 9 + last * 3 == (i // 3) * 3
            ]
            subset = records[records[:, c, 4] == i]
            ok = subset[:, c, 10 + c] > 0
            ids = np.r_[
                rng.permutation(np.flatnonzero(~ok))[:8],
                rng.permutation(np.flatnonzero(ok))[:24],
            ][:24]
            tot = []
            for j, seq in enumerate(subset[ids]):
                state = cases[j % len(cases)]
                xy = seq[c, 1:3]
                jitter = np.c_[
                    seq[:, 7:9], np.deg2rad(seq[:, 9]) * rng.choice([-1, 1], 4)
                ]
                neighbors(s, state, c, xy, jitter)
                d, _, r, held = diagnostics(s, c)
                assert held
                face = int(np.argmax(FACE_NORMALS @ r[2]))
                yaw = (i % 3 - 1) * np.pi / 2 + yaw_of(r @ FACE_RIGHT[face])
                shift = d[1] + rng.normal(0, 0.29)
                delta = features(xy[None], np.array([shift])) @ prior[i]
                delta += (edge_basis(xy[None]) @ edge[i]) * (
                    0.08 + 0.92 * (xy[1] / BOUNDS[1, 1]) ** 2
                )
                targets = xy + (delta + moves) / 1000
                base = versions[i, 0] + shift * versions[i, 1]
                proposals = solver.targets(np.tile(base, (len(targets), 1, 1)), targets)
                row = []
                for k, cmd in enumerate(proposals):
                    neighbors(s, state, c, xy, jitter)
                    for action in np.clip(cmd[:112], *s.model.actuator_ctrlrange.T):
                        s.step(action, render=False, telemetry=False)
                    hit, stats = measure(s, c, xy, face, yaw)
                    hit = hit and all(measure(s, t, xy, 0, 0)[0] for t in range(c))
                    row.append(float(hit))
                    logs.append(
                        np.r_[i, j, k, *xy, shift, *moves[k], *stats, float(hit)]
                    )
                tot.append(row)
            result = np.sum(tot, axis=0)
            k = np.argmax(result - 0.2 * np.linalg.norm(moves, axis=1))
            if result[k] >= result[0] + 2:
                labels[i] = moves[k]
                changes += result[k] - result[0]
            print(
                "mode",
                i,
                "outcomes",
                result.astype(int),
                "selected",
                labels[i],
                "gain",
                changes,
                flush=True,
            )
            np.save(DATA / "margin_examples.npy", np.stack(logs))
    finally:
        s.close()
    if changes >= 5:
        np.save(DATA / "margin.npy", labels)


if __name__ == "__main__":
    learn()
