"""Optimistic duration bound. No samples or states from acceptance."""

import itertools
from collections import Counter

import numpy as np
import torch

from brain_act.pixel import hot, load
from training.train_brain import ALL, BASES, TRANSFORMS, token


@torch.no_grad()
def counts(path):
    m = load(path).act.grasp
    turns = np.zeros((4, 24), int)
    for c, k in itertools.product(range(4), range(24)):
        r = ALL[k]
        prev = 3
        for n in range(6):
            z = m.intent(torch.cat([hot(0, 6), hot(token(r), 24)]))
            a = int(
                m.motor(
                    torch.cat([hot(c, 4), hot(int(z.argmax()), 24), hot(prev, 4)])
                ).argmax()
            )
            if a >= 3:
                assert np.array_equal(
                    np.linalg.matrix_power(
                        np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), a - 4
                    )
                    @ r
                    @ BASES[0],
                    np.eye(3),
                )
                turns[c, k] = n
                break
            r = TRANSFORMS[a] @ r
            prev = a
        else:
            raise RuntimeError("no release")
    print([dict(Counter(row.tolist())) for row in turns])
    for unit in (316, 288, 265):
        time = 80 + 145 + unit * turns + 150
        total = np.array(list(itertools.product(*time)))
        print(
            unit,
            "within 5000",
            np.mean(total.sum(1) <= 5000),
            "including nominal retry window",
            np.mean((total.sum(1) <= 5000) & (total.max(1) <= 1360)),
        )
    return turns


if __name__ == "__main__":
    counts("checkpoints/pixel-v2.pt")
