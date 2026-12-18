"""Refit the timing and top selection of the new pixel policy."""

import torch

from brain_act.pixel import load
from brain_act.pixel_order import Order
from training.pixel_brain import history
from training.pixel_motor import train


def main():
    actor = load("checkpoints/pixel-v2.pt")
    torch.manual_seed(37421)
    actor.brain.order = Order()
    actor.brain.order.load_state_dict(
        torch.load("checkpoints/pixel-order.pt", weights_only=True)
    )
    history(actor.brain, longer=True)
    train(actor.act, shorten=True)
    torch.save(
        {
            "order": True,
            "brain": actor.brain.state_dict(),
            "act": actor.act.state_dict(),
        },
        "checkpoints/pixel-v3.pt",
    )


if __name__ == "__main__":
    main()
