"""Four diagnostic episodes with the registered picture book, outside acceptance."""

import argparse
from pathlib import Path

import torch

from evaluate import checksum, write
from library_trial import DOG_PILOTS, arrange
from neural_trial import run_trial
from reference_policy import load
from training.kit_data import OUT, prepare
from trio_scene import TrioSim

SEED = 841610
WEIGHTS = "b76b426caeb29b255c016fdd78d742bd75bc796416827ae2d0ece1135c00c9f3"


@torch.inference_mode()
def episode(index, folder):
    prepare()
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{index:02}.npz"
    weights = OUT / "k56.pt"
    if checksum(weights) != WEIGHTS:
        raise ValueError("Unexpected checkpoint")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    net = load(weights)
    env = TrioSim()
    try:
        label, count = DOG_PILOTS[index]
        task, spec, shift = arrange(env, SEED, index, label, count)
        print("diagnostic", SEED, index, task.command, flush=True)
        row = run_trial(env, net, None, path, kit_task=task, verbose=True)
        row.update(
            seed=SEED,
            index=index,
            label=label,
            count=count,
            conditions=spec,
            displacement=shift,
            collections=3,
            trace_sha256=checksum(path),
            weights=WEIGHTS,
        )
        write(path.with_suffix(".json"), row)
        print(
            row["command"],
            row["available"],
            row["predicted"],
            row["placed"],
            row["success"],
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int, choices=range(len(DOG_PILOTS)))
    p.add_argument("--out", type=Path, default=Path("outputs/library/k57"))
    args = p.parse_args()
    episode(args.index, args.out)
