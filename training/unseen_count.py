"""First-tick diagnostic on previously unobserved table arrangements."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from reference_protocol import catalogue_index
from reference_scene import ReferenceSim, commands, sources
from training.reference_trial import run

if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--kit", type=Path, nargs=2, required=True, metavar=("ZIP", "JSON"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    labels, art = commands(*args.kit), sources(*args.kit)
    index = catalogue_index(
        torch.load(args.weights, weights_only=True, mmap=True), art, labels
    )
    run(
        expected_collection=index,
        scene=lambda: ReferenceSim(*args.kit, public=True),
        commands=labels,
        weights=args.weights,
        seed=47892513,
        output=args.out,
        metadata=art,
    )
