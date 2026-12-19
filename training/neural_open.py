"""Refit the whole ACT projection using visual intervention examples during withdrawal."""

import torch

from brain_act.neural import ActionDecoder, load
from training.neural_actions import train
from training.neural_readout import C
from training.neural_transfer import samples


def examples(s):
    for k, x, y in samples(s):
        if k >= 22:
            # At rest use the same opening as the wrist observation pose.
            y = y.copy()
            y[:, :, 5][abs(y[:, :, 5]) < 0.001] = 0.32
        yield k, x, y


if __name__ == "__main__":
    import sys

    ordered = "--ordered" in sys.argv
    torch.manual_seed(34983)
    m = ActionDecoder()
    train(m, examples, "open.pt", guarded=True)
    net = load(C + ("ordered.pt" if ordered else "relocate.pt"))
    net.act.decoder = m
    torch.save(net.state_dict(), C + ("reposition.pt" if ordered else "guarded.pt"))
