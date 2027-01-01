"""One fixed development check of the finer visual attention."""

from pathlib import Path

import torch

from reference_policy import load
from reference_scene import ReferenceSim, commands, sources
from training.kit_data import prepare
from training.reference_trial import run
from training.unseen_detail import field
from training.unseen_grip_data import MODELS
from training.vegetables import ARCHIVE, MANIFEST

if __name__ == "__main__":
    prepare()
    kit = (ARCHIVE, MANIFEST)
    weights = MODELS / "u20-dev.pt"
    if weights.exists():
        raise FileExistsError(weights)
    state = torch.load(MODELS / "u14.pt", weights_only=True, mmap=True)
    state["field"] = field()
    state["detail"] = torch.load(MODELS / "u20.pt", weights_only=True)
    torch.save(state, weights)
    out = Path("experiments/unseen/results/u20-first.json")
    run(
        scene=lambda: ReferenceSim(*kit, public=True),
        commands=commands(*kit),
        weights=weights,
        seed=1718602,
        output=out,
        metadata=sources(*kit),
        loader=load,
    )
