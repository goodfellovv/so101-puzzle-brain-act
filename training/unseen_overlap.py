"""Fit clearance embeddings for two contact scales. Use previous and new examples."""

from copy import deepcopy

import torch

from brain_act.kit import Destination
from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.unseen_destination import OUT, metrics, results, sample_groups
from training.unseen_grip_data import MODELS

DEST = MODELS / "u29.pt"


@torch.no_grad()
def fit(old):
    wider = Destination(True)
    wider.load_state_dict(torch.load(OUT, weights_only=True))
    net = deepcopy(old)
    # Weighted expected cost of an overlap and an unsafe approach.
    # Preserve the penalty for being very close to a previous placement.
    net.footprint.weight.copy_(
        1.65 * old.footprint.weight + 0.38 * wider.footprint.weight
    )
    net.support.weight.copy_(old.support.weight + 0.38 * wider.support.weight)
    net.prior.copy_(0.85 * old.prior + 0.15 * wider.prior)
    return net


@torch.no_grad()
def run():
    prepare()
    # The public U22 example and U20-dev share the same scene selection weights.
    base = MODELS / "u20-dev.pt"
    b = load(base if base.is_file() else MODELS / "u22.pt").brain
    new = fit(b.site)
    if DEST.exists():
        raise FileExistsError(DEST)
    torch.save(new.state_dict(), DEST)
    print("candidate", checksum(DEST), flush=True)
    batch = sample_groups(82346891, 4096)
    measures = [[], []]
    for i in range(0, len(batch[0]), 64):
        part = [v[i : i + 64] for v in batch]
        for j, model in enumerate((b.site, new)):
            measures[j].append(metrics(b, model, part))
    results(measures)


if __name__ == "__main__":
    run()
