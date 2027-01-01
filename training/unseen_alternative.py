"""One fixed development check of the independently fitted contrast encoder."""

from pathlib import Path

import torch

from contrast_policy import load
from reference_scene import ReferenceSim, commands, sources
from training.kit_data import prepare
from training.reference_trial import run
from training.unseen_grip_data import MODELS
from training.vegetables import ARCHIVE, MANIFEST

if __name__ == "__main__":
    prepare()
    kit = (ARCHIVE, MANIFEST)
    weights = MODELS / "u18-dev.pt"
    if weights.exists():
        raise FileExistsError(weights)
    state = torch.load(MODELS / "u14.pt", weights_only=True, mmap=True)
    state["contrast"] = torch.load(MODELS / "u18.pt", weights_only=True)
    torch.save(state, weights)
    out = Path("experiments/unseen/results/u18-first.json")
    run(
        scene=lambda: ReferenceSim(*kit, public=True),
        commands=commands(*kit),
        weights=weights,
        seed=1718602,
        output=out,
        metadata=sources(*kit),
        loader=load,
    )
