"""Reopen the combined checkpoint and measure both cameras from scratch."""

from argparse import ArgumentParser

import torch

from brain_act.kit import load
from evaluate import checksum
from training.kit_data import OUT, dataset, prepare
from training.trio_inventory import score as inventory_score
from training.trio_precision import score as wrist_score
from training.trio_transfer import evidence, read


def main(args):
    prepare()
    net = load(OUT / "k36.pt")
    if args.top:
        net.brain.view.propose.load_state_dict(read(args.top))
    if args.keys:
        net.brain.view.appearance.load_state_dict(read(args.keys))
    net.brain.inventory.load_state_dict(read(args.inventory))
    net.act.attention.propose.load_state_dict(read(args.wrist))
    path = OUT / (args.output + ".pt")
    if path.exists():
        raise FileExistsError(path)
    torch.save(net.state_dict(), path)
    print(path, checksum(path), flush=True)
    net = load(path)
    dev = (dataset("trio-dev"), dataset("dev"))
    signals = [evidence(net.brain, x[:, 0], y) for x, y in dev]
    top = inventory_score(net.brain.inventory, signals)
    hand = wrist_score(net.act.attention, dev)
    passed = top[0] == hand[0] == 0
    print("gate", passed, flush=True)
    if not passed:
        raise ValueError("Both submodels must pass the combined test")


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--top")
    cli.add_argument("--keys")
    cli.add_argument("--inventory", default="k39-inventory")
    cli.add_argument("--wrist", default="k39-wrist")
    cli.add_argument("--output", default="k39")
    main(cli.parse_args())
