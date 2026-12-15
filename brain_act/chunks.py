"""Small action chunk decoders. No physics or data files required."""

import numpy as np


def expand(points, degree=3):
    x = np.atleast_2d(points)
    terms = [np.ones(len(x))]
    import itertools

    for i in range(1, degree + 1):
        for cols in itertools.combinations_with_replacement(range(x.shape[1]), i):
            terms.append(x[:, cols].prod(1))
    return np.stack(terms, axis=1)


def decode(weights, x):
    return np.einsum("i,itj->tj", expand(x)[0], weights)


def turn_features(region, previous, roll):
    # Previous latent motor code and the measured joint angle.
    return np.r_[
        1.0,
        roll,
        roll**2,
        roll**3,
        np.eye(19)[region if previous == 9 else previous + 17],
    ]


def turn(w, region, previous, roll, mode):
    return np.einsum(
        "i,itj->tj", turn_features(region, previous, roll), w[f"flip{mode}"]
    )


def release_features(g, pose):
    return np.r_[np.eye(3)[g + 1], pose[1], pose[1] * g, pose[1] * g * g]


def release(w, cell, g, pose, h):
    return np.einsum("i,itj->tj", release_features(g, pose), w[f"release{cell}_{h}"])
