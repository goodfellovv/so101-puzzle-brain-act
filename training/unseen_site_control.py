"""Measure whether a learned site prior could generalize across physics pilots."""

from pathlib import Path

import numpy as np

DATA = Path("data/unseen")


def split(points, offset):
    return points[:, offset : offset + 2], points[:, -6:-4], 1 - points[:, -1]


def examples():
    yield split(np.load(DATA / "scatter.npy"), 4)
    for i in [0, 1]:
        yield split(np.load(f"data/closed/landing-learn-compare-{i}.npy"), 3)


def evaluate():
    x, y, f = (np.concatenate(t) for t in zip(*examples(), strict=True))
    assert len(x) == 960
    signals = np.stack([f, np.minimum(np.linalg.norm(y, axis=1), 3)], 1)
    held = [
        split(np.load(DATA / "scatter-dev.npy"), 4),
        split(np.load(DATA / "depth-rgb.npy")[:, 0], 2),
    ]
    assert sum(len(h[0]) for h in held) == 960
    passes = np.ones(2, dtype=bool)
    for test, _, label in held:
        d = (test[:, None] - x) / [0.007, 0.017]
        w = np.exp(-0.5 * np.square(d).sum(2))
        pred = (w @ signals + 10 * signals.mean(0)) / (w.sum(1, keepdims=True) + 10)
        for k, risk in enumerate(pred.T):
            difference = risk[label == 1, None] - risk[label == 0]
            auc = np.mean((difference > 0) + 0.5 * (difference == 0))
            quartiles = label[risk.argsort()].reshape(4, -1).mean(1)
            passes[k] &= (auc >= 0.6) and (quartiles[-1] - quartiles[0] >= 0.02)
            print(
                "n",
                len(test),
                "signal",
                k,
                "auc",
                round(float(auc), 5),
                "quartiles",
                quartiles,
            )
    print("actionable", passes)


if __name__ == "__main__":
    evaluate()
