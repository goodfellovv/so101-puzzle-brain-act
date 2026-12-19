"""Combine the validated N44 action head and N45 wrist classifier."""

import torch

from brain_act.neural import load
from training.neural_readout import C

if __name__ == "__main__":
    net = load(C + "precise.pt")
    net.act.attention.identify[4].load_state_dict(
        torch.load(C + "distilled1.pt", weights_only=True)
    )
    torch.save(net.state_dict(), C + "candidate46.pt")
