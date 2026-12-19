"""Refit the bilinear layer in high precision using the exact single-item decoder."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brain_act.neural import load
from sim import Sim
from training.neural_actions import pairs
from training.neural_open import examples
from training.neural_readout import C


def fit(m, source=examples):
    s = Sim(render=False)
    keys = []
    weights = []
    try:
        for code, beta, _, _ in pairs(m, s, source, True):
            keys.extend((code, j) for j in range(len(beta)))
            weights.extend(beta)
    finally:
        s.close()
    with torch.inference_mode():
        action, position = torch.tensor(keys).T
        a = F.one_hot(action, 64).float()
        p = F.one_hot(position, 18).float()
        h = (
            torch.cat(
                [
                    m.expand(m.decode(u[None], v[None]))
                    for u, v in zip(a, p, strict=True)
                ]
            )
            .double()
            .numpy()
        )
        target = np.stack(weights).reshape(len(keys), -1)
        w = np.linalg.pinv(h, rcond=1e-10) @ target
        print("regression residual", abs(h @ w - target).max(), flush=True)
    m.commands.weight = nn.Parameter(
        torch.from_numpy(w.reshape(896, 96, 90).transpose(1, 0, 2).copy())
    )


if __name__ == "__main__":
    torch.backends.nnpack.set_flags(False)
    net = load(C + "reposition.pt")
    fit(net.act.decoder)
    torch.save(net.state_dict(), C + "precise.pt")
