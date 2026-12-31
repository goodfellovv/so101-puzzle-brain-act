"""Combine general and goal-specific neural in-hand recognition before skill selection."""

import torch
from torch import nn

from brain_act.kit import build as kit_controller
from reference_policy import PrintedACT, feature


class FusedGrip(nn.Module):
    def __init__(self, general, reliability):
        super().__init__()
        self.general = general
        self.register_buffer("reliability", reliability)
        self.register_buffer("bank", torch.zeros(1, 24, 1178), persistent=False)

    def forward(self, crops):
        printed, coeff = self.bank.split([1176, 2], -1)
        query = feature(crops[:, :588].unflatten(1, (3, 196)), self.reliability)
        specialized = 48 * (printed @ query.unsqueeze(-1)).squeeze(-1)
        both = torch.stack([self.general(crops), specialized], -1)
        return (both * coeff).sum(-1)


def build(state):
    net = kit_controller(state["base"])
    act = net.act
    act.contact.read = FusedGrip(act.contact.read, state["reliability"])
    alpha = state["scale"].exp()[:, None, None].expand(-1, 4, 24, -1)
    net.act = PrintedACT(act, torch.cat([state["grip"], alpha], -1))
    return net.eval()


def load(path):
    return build(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
