"""Combine independently validated modules from this run."""

from argparse import ArgumentParser

import torch

from brain_act.neural import load
from training.neural_readout import C


def combine(clearance=False):
    net = load(C + "aligned.pt")
    if clearance:
        brain = load(C + "priority.pt").brain
        net.brain.select = brain.select
        net.brain.occupation = brain.occupation
    torch.save(net.state_dict(), C + "candidate.pt")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--clearance", action="store_true")
    combine(**vars(p.parse_args()))
