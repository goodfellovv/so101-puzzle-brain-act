"""Offline cost labels for the wrist network. No policy-time search."""

import numpy as np
import torch

from training.neural_readout import C
from training.train_brain import ALL, TRANSFORMS, Z, token


@torch.no_grad()
def counts():
    from brain_act.neural import Contact

    m = Contact()
    m.load_state_dict(torch.load(C + "contact.pt", weights_only=True))
    c, k, h = torch.cartesian_prod(torch.arange(4), torch.arange(24), torch.arange(4)).T
    code = (
        m.motor(torch.cat([torch.eye(4)[c], torch.eye(24)[k], torch.eye(4)[h]], 1))
        .argmax(1)
        .reshape(4, 24, 4)
    )
    table = np.zeros((4, 24), int)
    for cell, key in np.ndindex(4, 24):
        last = 3
        i = key
        for n in range(7):
            choice = int(code[cell, i, last])
            if choice >= 3:
                table[cell, key] = n
                break
            i = token(TRANSFORMS[choice] @ ALL[i])
            last = choice
        else:
            raise RuntimeError("untrained transition")
    shift = np.array([[token(r @ x) for x in ALL] for r in (Z.T, Z)])
    return table, shift


if __name__ == "__main__":
    c, shift = counts()
    base = c[:, None, :]
    alternate = c[:, shift]
    best = np.minimum(base, alternate)
    print(
        "first",
        c.mean(),
        "oracle",
        best.mean(),
        "saved",
        (base - best).mean(),
        "shorter",
        int((alternate < base).sum()),
        "of",
        best.size,
    )
    print(
        "turns",
        np.bincount(np.broadcast_to(base, best.shape).flatten()),
        np.bincount(best.flatten()),
    )
