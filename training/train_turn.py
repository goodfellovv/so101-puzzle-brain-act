"""Fit a shared tilt head to the aggregated rollouts. Three separate regrasp heads."""

import numpy as np
from scipy.interpolate import CubicSpline

from brain_act.chunks import turn_features


def resize(actions, n):
    if n == 0:
        return actions[:, :0]
    a = CubicSpline(np.arange(actions.shape[1]), actions, axis=1)
    return a(np.linspace(0, actions.shape[1] - 1, n))


def compact(a):
    groups = [
        (0, 31, 26),
        (31, 38, 3),
        (38, 66, 26),
        (66, 73, 4),
        (73, 109, 33),
        (109, 116, 4),
        (116, 140, 21),
        (140, 146, 4),
        (146, 169, 22),
        (169, 183, 12),
        (183, 195, 9),
        (195, 217, 22),
        (217, 225, 6),
        (225, 255, 28),
        (255, 273, 16),
        (273, 278, 4),
        (278, 294, 14),
        (294, 316, 19),
        (316, 337, 19),
        (337, 361, 23),
        (361, 396, 10),
    ]
    return np.concatenate([resize(a[:, l:r], n) for l, r, n in groups], axis=1)


def fit():
    w = dict(np.load("checkpoints/M02-all.npz"))
    data = np.load("data/roll-dagger.npz")
    y = data["y"]
    x = data["x"]
    f = np.stack(
        [
            turn_features(int(m), int(g if g != 9 else a), q)
            for m, a, g, _, _, _, _, q, *_ in x
        ]
    )
    reg = np.eye(f.shape[1]) * 0.35
    reg[:4, :4] *= 0.001
    coef = np.linalg.solve(f.T @ f + reg, f.T @ y.reshape(len(y), -1)).reshape(
        -1, 225, 6
    )
    for g in (-1, 0, 1):
        orig = w.pop(f"turn_{g}")
        full = np.zeros((len(coef), 396, 6))
        full[:, :225] = coef
        full[0, 225:] = orig[0, 225:]
        w[f"flip{g}"] = compact(full).astype("f")
    print(w["flip0"].shape)
    np.savez("checkpoints/D04.npz", **w)


if __name__ == "__main__":
    fit()
