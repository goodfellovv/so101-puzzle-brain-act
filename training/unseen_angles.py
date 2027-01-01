"""Ablate shared orientation pooling with frozen projected image codes."""

import torch

from library_scene import ROOT
from reference_policy import load
from training.kit_data import OUT, dataset, prepare
from training.kit_identity import offsets
from training.trio_transfer import availability, evidence, pose


def windows(n):
    angle = torch.arange(4)[:, None] * torch.pi / 2 + (
        torch.arange(n)[None] - (n - 1) / 2
    ) * torch.pi / (2 * n)
    return offsets(angle)


def numeric(value):
    return value[0], value[1]


@torch.inference_mode()
def run():
    prepare()
    for n in (5, 15):
        model = load(OUT / "k56.pt")
        b, act = model.brain, model.act.core
        b.view.appearance.windows = windows(n)
        act.attention.appearance.windows = windows(n)
        x, y = dataset("trio-dev")
        test = evidence(b, x[:, 0], y)
        a, f = availability(b.inventory, test)
        print(n, "catalogue", a, f, flush=True)
        print(n, "wrist", pose(act.attention, x[:, 1], y), flush=True)
        data = []
        for i in range(4):
            x, t, keys = torch.load(
                ROOT / f"k54-1-{i}.pt", weights_only=True, mmap=True
            )
            b.view.appearance.keys.copy_(keys)
            data.append(evidence(b, x, t))
        s, g = availability(
            b.inventory, tuple(torch.cat(z) for z in zip(*data, strict=True))
        )
        print(
            n,
            "synthetic",
            s,
            g,
            "total",
            sum(a) + sum(s[1:]),
            "full",
            f[0] + g[0],
            "/",
            f[1] + g[1],
            flush=True,
        )


if __name__ == "__main__":
    run()
