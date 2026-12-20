"""Stratify wrist perception failures using diagnostic images and development releases."""

import numpy as np
import torch

from brain_act.neural import Contact
from training.float_data import DATA, OUT


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    z = np.vstack(
        [np.load(DATA / name) for name in ("shrink_new.npy", "shrink_old.npy")]
    )
    error = np.abs(z[:, 4] - z[:, 5])
    for key in (0, 1):
        ids = z[:, -1] == key
        print(
            "success",
            key,
            "n",
            ids.sum(),
            "shift p50/95",
            np.percentile(error[ids], [50, 95]),
            "errors over .7",
            (error[ids] > 0.7).sum(),
        )
    shift = Contact().shift
    shift.load_state_dict(torch.load(OUT / "shift.pt", weights_only=True))
    _, (x, y) = torch.load(DATA / "inhand.pt", weights_only=True)
    mask = np.repeat(np.load("data/D048.npz")["meta"][:, 1] == 9, 16)
    error = (shift(x).flatten() - y).abs().numpy()
    for name, ids in [("initial", mask), ("regrasp", ~mask)]:
        print(
            name,
            ids.sum(),
            np.percentile(error[ids], [50, 95, 100]),
            "over .7",
            (error[ids] > 0.7).sum(),
        )


if __name__ == "__main__":
    run()
