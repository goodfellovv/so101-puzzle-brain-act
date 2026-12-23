"""Refit the small ACT motor projection by regression on physical outcomes."""

import numpy as np
import torch

from brain_act.floating import load
from sim import CELL_CENTERS
from training.closed_data import OUT, prepare
from training.closed_outcome import report
from training.float_teacher import BOUNDS


def basis(xy, z):
    x, y = (xy.T - np.array([[0.204], [0]])) / np.array([[0.016], [0.086]])
    return np.column_stack([np.ones(len(z)), x, y, z, y * y - 1 / 3])


def fit_errors(a):
    target = np.sign(CELL_CENTERS[int(a[0, 1]) // 9]) * 0.49
    x = basis(a[:, 3:5], a[:, 6])
    y = target - a[:, 7:9]
    # Reduce the influence of falls and collisions unrelated to grasp offset.
    weights = np.minimum(1, 1.3 / (np.linalg.norm(y, axis=1) + 0.0001))
    reg = np.diag([10.0, 14.0, 9.0, 13.0, 13.0])
    return np.linalg.solve((x.T * weights) @ x + reg, (x.T * weights) @ y)


def inputs(net, xy, z):
    loc = net.location(torch.tensor(np.c_[xy, z], dtype=torch.float32)).numpy()
    return np.c_[np.ones(len(z)), z, loc]


@torch.no_grad()
def train():
    prepare()
    net = load(OUT / "compare.pt")
    a = report(["compare"])
    rng = np.random.default_rng(744937)
    site = rng.uniform(*BOUNDS, (1376, 2))
    z = rng.uniform(-3.4, 3.4, len(site))
    n = 1216
    x = inputs(net.act, site, z)
    inv = np.linalg.pinv(x[:n], rcond=1e-5)
    layer = net.act.decoder.factor.weight
    # Training labels come from the old visual motor head at a more reliable
    # grasp-conditioned landing. Export a single learned matrix of the same size.
    w = layer[:, -(36 * 58 + 8) : -8].view(layer.size(0), 36, 58)
    for code in np.unique(a[:, 1]).astype(int):
        transform = fit_errors(a[a[:, 1] == code])
        difference = basis(site, z) @ transform
        y = inputs(net.act, site + difference * 0.001, z)
        weights = w[:, code].numpy().astype(float)
        # Least-squares projection of the motor codes onto the current features.
        delta = (inv @ (y - x)[:n]) @ weights.T
        pred = x[n:] @ (weights.T + delta)
        truth = y[n:] @ weights.T
        error = np.max(abs(pred - truth))
        print(
            "code",
            code,
            "mean label change mm",
            difference.mean(0).round(3),
            "max latent error",
            round(error, 6),
            flush=True,
        )
        assert np.isfinite(error) and error < 0.002
        w[:, code].add_(torch.tensor(delta.T, dtype=w.dtype))
    torch.save(net.state_dict(), OUT / "calibrated.pt")


if __name__ == "__main__":
    train()
