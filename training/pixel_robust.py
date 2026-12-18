"""Refit the in-hand action classifier from training-only contact outcomes."""

import torch

from brain_act.pixel import Grasp
from training.pixel_budget import counts
from training.pixel_grasp import curriculum


def main():
    torch.manual_seed(24577)
    model = Grasp()
    curriculum(model, robust=True)
    state = torch.load("checkpoints/pixel-v6.pt", weights_only=True)
    for k, v in model.motor.state_dict().items():
        state["act"]["grasp.motor." + k] = v
    torch.save(state, "checkpoints/pixel-v7.pt")
    counts("checkpoints/pixel-v7.pt")


if __name__ == "__main__":
    main()
