"""Check portable enrollment and count exact decisions in a public simulator."""

from pathlib import Path

import torch

from evaluate import checksum
from reference_policy import build
from reference_scene import ReferenceSim, commands, sources
from training.kit_data import prepare
from training.reference_trial import run
from training.unseen_grip_data import MODELS
from training.vegetables import ARCHIVE, MANIFEST
from unseen_setup import install, portable


def check():
    prepare()
    baseline = torch.load(MODELS / "u07.pt", weights_only=True, mmap=True)
    pack = MODELS / "u11-package.pt"
    locked = MODELS / "u11.pt"
    if pack.exists() or locked.exists():
        raise FileExistsError(pack)
    torch.save(portable(baseline), pack)
    new = install(torch.load(pack, weights_only=True, mmap=True), ARCHIVE, MANIFEST)
    torch.testing.assert_close(
        build(baseline).state_dict(), build(new).state_dict(), rtol=0, atol=0
    )
    print("identical parameters", checksum(pack), flush=True)
    torch.save(new, locked)
    return locked


if __name__ == "__main__":
    path = check()
    kit = (ARCHIVE, MANIFEST)
    run(
        scene=lambda: ReferenceSim(*kit, public=True),
        commands=commands(*kit),
        weights=path,
        seed=1718602,
        output=Path("experiments/unseen/results/u11.json"),
        metadata=sources(*kit),
    )
