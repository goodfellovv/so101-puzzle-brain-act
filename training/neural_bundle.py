"""Combine trained top feedback and the independently validated wrist encoder."""

import torch

from brain_act.neural import load
from training.neural_readout import C


def package():
    m = load(C + "feedback.pt")
    m.act.attention.load_state_dict(torch.load(C + "refined.pt", weights_only=True))
    torch.save(m.state_dict(), C + "n16.pt")


if __name__ == "__main__":
    package()
