"""Verifies the frozen stochastic value policy on withheld histories."""

import torch

from evaluate import checksum
from training.kit_data import prepare
from training.unseen_patience import MODELS, create
from training.unseen_patience_check import SEED, N, measure, site


def run():
    prepare()
    assert (
        checksum(MODELS / "u116.pt")
        == "94e5b26235954f1c84de55215798cfb3e190f9a4d18099329d089527cf0f98a1"
    )
    nets = [create(), create("u116")]
    accepted = True
    for seed, alternate in ((SEED, False), (94117224, True)):
        for i, kind in enumerate(("temporary", "blocked", "bump", "late")):
            before, after = [
                measure(
                    model,
                    kind,
                    torch.Generator().manual_seed(seed + i),
                    alternate=alternate,
                )
                for model in nets
            ]
            ok = after[1] <= 0.005 * N
            if kind in ("late", "blocked"):
                ok &= after[0] >= 0.95 * N
            else:
                ok &= after[0] >= 0.98 * N and after[0] >= before[0] - 0.01 * N
            accepted &= ok
            print(seed, kind, "base", before, "new", after, "meets", ok, flush=True)
    guard = site(nets)
    print("passed", accepted and guard, flush=True)


if __name__ == "__main__":
    run()
