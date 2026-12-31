"""Independent first-tick benchmark with the original frozen reference policies."""

import argparse
import json
from pathlib import Path

import torch

from evaluate import checksum, write
from reference_scene import ReferenceSim, commands, sources
from reference_setup import BASES, register
from training.kit_data import OUT, prepare
from training.reference_trial import run
from training.vegetables import ARCHIVE, MANIFEST

FROZEN = Path("experiments/library/cards/frozen.json")
SEED = 80328517
VEGETABLES = "4919b0f060b27b53ef46e3d31af68ab580ef5180aad78d40cc9134c58c8476ad"


def original():
    expected = json.loads(FROZEN.read_text())
    hashes = {key: checksum(OUT / (key + ".pt")) for key in BASES}
    if expected != hashes:
        raise ValueError("Reference training weights differ from K56")
    return hashes


def check(archive, manifest, dest):
    prepare()
    if archive == ARCHIVE and checksum(archive) != VEGETABLES:
        raise ValueError("Unexpected test archive")
    dest.mkdir(exist_ok=False, parents=True)
    metadata = dict(sources(archive, manifest), sources=original())
    labels = commands(archive, manifest)
    weights = dest / "model.pt"
    state = register([(archive, manifest)])
    torch.save(state, weights)
    with torch.device("cpu"):
        copy = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
        torch.testing.assert_close(copy, state, rtol=0, atol=0)
    del copy, state
    plan = {
        "seed": SEED,
        "weights": checksum(weights),
        "images": metadata,
        "commands": labels[12:],
    }
    write(dest / "inputs.json", plan)
    print(plan, flush=True)
    run(
        scene=lambda: ReferenceSim(archive, manifest),
        commands=labels,
        weights=weights,
        seed=SEED,
        output=dest / "first.json",
        metadata=metadata,
    )
    if (
        sources(archive, manifest) != {k: metadata[k] for k in ("archive", "card")}
        or original() != metadata["sources"]
        or checksum(weights) != plan["weights"]
    ):
        raise ValueError("Inputs changed during benchmark")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--kit",
        type=Path,
        nargs=2,
        default=(ARCHIVE, MANIFEST),
        metavar=("ZIP", "JSON"),
    )
    p.add_argument("--out", type=Path, default=Path("outputs/library/k58"))
    args = p.parse_args()
    check(*args.kit, args.out)
