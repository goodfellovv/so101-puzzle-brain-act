"""Analyse the training sensor distribution for initial grips vs regrips."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import Contact
from brain_act.unseen import DepthEncoder
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS, RANGES
from training.unseen_grip_fit import quantiles


def grouped(split):
    seed, total, series = RANGES[split]
    rng = np.random.default_rng(seed)
    with np.load(f"data/D{series:03}.npz") as source:
        meta, states = source["meta"], source["states"]
    for g in range(total):
        _, x, y = torch.load(
            DATA / f"grip-{split}-{g:02}.pt", weights_only=True, mmap=True
        )
        cohorts, joints = [], []
        for j in range(8):
            idx = int(rng.integers(len(states)))
            c = int(meta[idx, 0] % 4)
            last = int(meta[idx, 2] if meta[idx, 2] != 9 else meta[idx, 1])
            for r, code in enumerate(rng.permutation(24)):
                ids = rng.permutation(4)
                rng.uniform(-3.75, 3.75)
                assert (ids[c], code) == tuple(y[j * 24 + r, :2].long().tolist())
                cohorts.append(last)
                joints.append(states[idx, 1:7])
        yield (
            x.float() / 255,
            y[:, 2],
            torch.tensor(cohorts),
            torch.tensor(np.array(joints)).float(),
        )


def initial():
    # Both files share the original ACT. U22 is the public example release.
    path = MODELS / "u14.pt"
    if not path.is_file():
        path = MODELS / "u22.pt"
    state = torch.load(path, weights_only=True, mmap=True)["base"]
    prefix = "act.contact.shift."
    model = Contact().shift
    model.load_state_dict(
        {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    )
    return model.eval()


@torch.no_grad()
def analyze():
    prepare()
    baseline = initial()
    vision = DepthEncoder().eval()
    vision.load_state_dict(torch.load(MODELS / "u03.pt", weights_only=True))
    values = []
    for rgb, truth, k, _ in grouped("dev"):
        gray = F.avg_pool2d(rgb[:, :, :96, 8:88].mean(1, True), 4)
        old = baseline((gray - 0.4).flatten(1)).flatten()
        new = vision(rgb).flatten()
        values.append((k, old - truth, new - truth))
    k, a, b = (torch.cat(column) for column in zip(*values, strict=True))
    for label, mask in zip(
        ["all", "initial", "regrips", "left", "center", "right"],
        [k != 10, k == 9, k != 9, k == -1, k == 0, k == 1],
        strict=True,
    ):
        print(
            label,
            int(mask.sum()),
            *[[round(v, 4) for v in quantiles(x[mask])] for x in (a, b)],
            flush=True,
        )
    print(
        "p95 differences",
        *[round(quantiles(z)[1] - quantiles(z[k != 9])[1], 4) for z in (a, b)],
        flush=True,
    )


if __name__ == "__main__":
    analyze()
