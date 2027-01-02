"""Four diagnostic episodes with the registered picture book, outside acceptance."""

import argparse
from pathlib import Path

import torch

from evaluate import checksum, write
from library_trial import arrange
from neural_trial import run_trial
from reference_policy import load
from reference_protocol import bind_catalogue, options, schedule
from training.kit_data import prepare


@torch.inference_mode()
def episode(index, folder, protocol, *, verbose=True):
    prepare()
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{index:02}.npz"
    weights = protocol.weights
    if checksum(weights) != protocol.digest:
        raise ValueError("Unexpected checkpoint")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    net = load(weights)
    env = protocol.environment()
    try:
        label, count = protocol.trials[index]
        task, spec, shift = arrange(env, protocol.seed, index, label, count)
        task.command = protocol.labels[label]
        metadata = protocol.metadata
        if protocol.public:
            metadata.update(
                bind_catalogue(
                    task,
                    torch.load(weights, weights_only=True, mmap=True),
                    metadata["sources"],
                    protocol.labels,
                )
            )
        print("trial", protocol.seed, index, task.command, flush=True)
        row = run_trial(env, net, None, path, kit_task=task, verbose=verbose)
        row.update(
            seed=protocol.seed,
            index=index,
            label=label,
            count=count,
            conditions=spec,
            displacement=shift,
            collections=3,
            trace_sha256=checksum(path),
            weights=protocol.digest,
            **metadata,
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
        return row
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int, choices=range(4))
    p.add_argument("--out", type=Path, default=Path("outputs/library/k57"))
    options(p)
    args = p.parse_args()
    if args.kit and args.out == Path("outputs/library/k57"):
        p.error("Use --out to keep separate diagnostics")
    episode(args.index, args.out, schedule(args.kit, args.benchmark))
