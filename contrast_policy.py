"""Experimental inventory with separate colour and contrast evidence."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.catalogue import (
    CatalogueView,
    ContextInventory,
    Inventory,
    VisibleAttention,
)
from reference_policy import build as reference


class ContrastView(CatalogueView):
    def __init__(self, kits=3):
        super().__init__(kits)
        self.appearance = VisibleAttention(kits)

    @staticmethod
    def unit(x):
        y = x.unflatten(-1, (3, 81))
        return F.normalize((y - y.mean(-1, True)).flatten(-2), dim=-1, eps=1e-5)

    def retrieve(self, frame):
        attention, ix, features, colour, belief = super().retrieve(frame)
        patches = self.appearance.query(
            frame, self.positions[ix] + 4 * features[:, :, 1:3]
        )
        pixels = patches[..., :243]
        structural = (
            F.linear(self.unit(pixels), self.unit(self.appearance.keys))
            * self.appearance.temp
        )
        texture = (
            structural.amax(-2)
            .transpose(-1, -2)
            .unflatten(-2, (self.appearance.keys.shape[0] // 6, 6))
            .flatten(-2)
        )
        return attention, ix, features, torch.cat([colour, texture], -1), belief


class ContrastHead(ContextInventory):
    def __init__(self):
        super().__init__()
        self.vote[0] = nn.Linear(16, 24)

    @staticmethod
    def signals(vision, identity):
        a, b = identity.split(24, -1)

        def margin(scores):
            z = scores.topk(2, -1).values
            return (z[..., 0] - z[..., 1]) / 10

        features = torch.stack(
            [
                margin(a),
                margin(b),
                ((a + b).amax(-1) - a.amax(-1) - b.amax(-1)) / 10,
                (a.amax(-1) - b.amax(-1)) / 10,
            ],
            -1,
        )
        return torch.cat(
            [Inventory.signals(vision, a), Inventory.signals(vision, b), features], -1
        )


def build(state):
    model = reference(state)
    kits = state["grip"].size(0)
    with torch.device("meta"):
        view = ContrastView(kits)
        head = ContrastHead()
    view.load_state_dict(model.brain.view.state_dict(), assign=True)
    head.load_state_dict(state["contrast"], assign=True)
    model.brain.view = view
    model.brain.inventory = head
    return model.eval()


def load(path):
    return build(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
