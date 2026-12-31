"""K68. The paired test uses the same fixed disturbance as K65 with new weights."""

import argparse
import json
from pathlib import Path

import numpy as np

import placement_policy
from evaluate import checksum, write
from pixel_layout import NAME, layout
from training.kit_data import OUT, prepare
from training.paired_return import (
    INDEX,
    SEED,
    CheckScene,
    kit,
    replay,
    require,
    trial,
    verify,
)

BASE = Path("outputs/library/k67")
TEST = Path("outputs/library/k68")
WEIGHT = OUT / "k67.pt"
HASH = "32da57b3663f5f17b2982bd7641e3761c7fb8af13ca5ef3557d3535486277395"


def fixed_plan():
    return json.loads(
        Path("experiments/library/pilots/k65/intervention.json").read_text()
    )


def check():
    ref = BASE / "01.npz"
    row = json.loads(ref.with_suffix(".json").read_text())
    require(row["trace_sha256"] == checksum(ref), "control changed")
    sim = CheckScene(render=False)
    try:
        with np.load(ref) as log:
            replay(
                sim, layout, SEED, None, INDEX, dict(row, key=NAME), log, kit_task=kit()
            )
    finally:
        sim.close()
    plan = dict(fixed_plan(), baseline=checksum(ref), weights=HASH)
    write(TEST / "intervention.json", plan)
    verify(plan, folder=TEST, reference=ref)
    from training.return_checks import inspect

    print("control", row["success"], row["steps"], row["placed"])
    for boundary in inspect(TEST):
        print(boundary)
    require(row["success"], "control failed")


if __name__ == "__main__":
    prepare()
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["control", "disturb", "check", "video"])
    parser.add_argument("--out", type=Path, default=Path("paired-k67.mp4"))
    args = parser.parse_args()
    case = args.case
    require(checksum(WEIGHT) == HASH, "K67 weights changed")
    if case == "check":
        check()
    elif case == "video":
        from training.return_video import render

        render(args.out, TEST, BASE / "01.npz", "K67")
    else:
        folder = BASE if case == "control" else TEST
        folder.mkdir(parents=True, exist_ok=False)
        trial(
            None if case == "control" else fixed_plan(),
            folder=folder,
            net=placement_policy.load(WEIGHT),
        )
