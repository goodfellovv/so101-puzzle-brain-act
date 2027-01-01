"""U41. Test the decision model after a displaced piece before the next selection."""

from copy import deepcopy
from pathlib import Path

import torch

from brain_act.kit import Destination
from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.unseen_destination import metrics, sample_groups
from training.unseen_grip_data import MODELS


@torch.inference_mode()
def run():
    prepare()
    b = load(MODELS / "u22.pt").brain
    new = deepcopy(b.outcome)
    new.load_state_dict(torch.load(MODELS / "u38.pt", weights_only=True))
    site = Destination(True)
    site.load_state_dict(torch.load(MODELS / "u29.pt", weights_only=True))
    dataset = sample_groups(82346891, 4096)
    statistics = []
    for model in (b.outcome, new):
        b.outcome = model
        pieces = []
        for i in range(0, len(dataset[0]), 64):
            batch = tuple(z[i : i + 64] for z in dataset)
            pieces.append(metrics(b, site, batch))
        missed = torch.cat(pieces)
        stats = int(missed[:, 1].sum()), int((missed[:, 0] < 0.050).sum())
        statistics.append(stats)
        print("wrong and near", stats, flush=True)
    old, active = statistics
    if active[0] > old[0] or active[1] > old[1]:
        print("passed False", flush=True)
        return
    state = torch.load(MODELS / "u14.pt", weights_only=True, mmap=True)
    for k, v in new.state_dict().items():
        state["base"]["brain.outcome." + k] = v
    dest = MODELS / "u41.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.save(state, dest)
    print("passed True", dest, checksum(dest), flush=True)


def perturb():
    from training.unseen_recovery import run as physical

    physical(weights=MODELS / "u41.pt", folder=Path("outputs/unseen/u41"), offset=-20)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--perturb", action="store_true")
    if parser.parse_args().perturb:
        perturb()
    else:
        run()
