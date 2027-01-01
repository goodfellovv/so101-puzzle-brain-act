"""Combine independently evaluated components and recheck initial decisions."""

import json
from pathlib import Path

import torch

from evaluate import checksum
from reference_scene import ReferenceSim, commands, sources
from training.kit_data import prepare
from training.reference_trial import run
from training.unseen_grip_data import MODELS
from training.vegetables import ARCHIVE, MANIFEST
from unseen_setup import install


def bundle(use_presence):
    def read(key):
        return torch.load(MODELS / (key + ".pt"), weights_only=True, mmap=True)

    data = read("u11-package")
    movement = read("u12")
    for k, v in movement.items():
        name = "act." + k
        assert data["core"]["base"][name].shape == v.shape
        data["core"]["base"][name] = v
    if use_presence:
        data["core"]["inventory"] = read("u13")
    return data


def write(pack, key):
    kit = (ARCHIVE, MANIFEST)
    weights = MODELS / (key + ".pt")
    p = MODELS / (key + "-package.pt")
    if p.exists() or weights.exists():
        raise FileExistsError(weights)
    torch.save(pack, p)
    torch.save(install(pack, *kit), weights)
    print(
        "package", p, checksum(p), "diagnostic", weights, checksum(weights), flush=True
    )
    return weights


if __name__ == "__main__":
    prepare()
    kit = (ARCHIVE, MANIFEST)
    weights = write(bundle(True), "u14a")
    out = Path("experiments/unseen/results/u14-first.json")
    run(
        scene=lambda: ReferenceSim(*kit, public=True),
        commands=commands(*kit),
        weights=weights,
        seed=1718602,
        output=out,
        metadata=sources(*kit),
    )
    score = json.loads(out.read_text())
    passes = score["gate"] and score["per_count"][0] >= 39
    print("adopt U13", passes, flush=True)
    write(bundle(passes), "u14")
