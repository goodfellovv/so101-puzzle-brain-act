"""Training-set estimate of how many layouts require additional space."""

import itertools

import numpy as np

from pixel_layout import sample

CELLS = np.array(
    [[0.2195, 0.0205], [0.2605, 0.0205], [0.2195, -0.0205], [0.2605, -0.0205]]
)
SPOTS = np.array([[0.15, -0.112], [0.15, 0.112], [0.232, -0.114], [0.232, 0.114]])


def run():
    positions = np.array([sample(563402, i)[0] for i in range(2000)])
    distances = np.max(np.abs(positions[:, :, None, :] - CELLS), axis=-1)
    available = np.linalg.norm(positions[:, :, None, :] - SPOTS, axis=-1).min(1) > 0.069
    order = np.array(list(itertools.permutations(range(4)))).argsort(1)
    later = order[:, :, None] > order[:, None, :]
    for width in (0.045, 0.05, 0.055):
        collision = distances < width
        carry = (collision[:, None, :, :] & later).any(3).sum(2).min(1)
        need = np.bincount(carry, minlength=4)
        after = np.sum((carry <= 2) & (carry <= available.sum(1)))
        print(
            "width",
            width,
            "minimum moves",
            need,
            "covered",
            after,
            "extra",
            after - need[0],
            flush=True,
        )


if __name__ == "__main__":
    run()
