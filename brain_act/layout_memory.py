"""Neural memory selection over multiple registered print arrangements."""

import torch
from torch import nn


class LayoutMemory(nn.Module):
    """Gather visual keys by picture address. No positions or actuator values."""

    def __init__(self, base, tables, name):
        super().__init__()
        indices = sorted(tables)
        self.width = 1 if name == "grip" else 24
        count = base.shape[0] // self.width
        if not indices or indices[0] < 2 or indices[-1] >= count:
            raise ValueError("Invalid catalogue bank")
        values = torch.stack([tables[i][name] for i in indices])
        if self.width == 1:
            values = values.unsqueeze(2)
        if values.shape[1:] != (6, self.width, *base.shape[1:]):
            raise ValueError("Invalid print memory")
        self.register_buffer("indices", torch.tensor(indices))
        self.register_buffer("rows", torch.arange(len(indices)))
        self.register_buffer("visual", values)

    def forward(self, base, address):
        # The controller handles a single robot. One address vector per kit.
        picture = address.reshape(-1, 6).index_select(0, self.indices).argmax(1)
        keys = self.visual[self.rows, picture]
        return (
            base.unflatten(0, (-1, self.width))
            .index_copy(0, self.indices, keys)
            .flatten(0, 1)
        )


class CatalogueACT(nn.Module):
    def __init__(self, act, tables):
        super().__init__()
        self.act = act
        self.hand = LayoutMemory(act.core.attention.appearance.keys, tables, "hand")
        self.grip = LayoutMemory(act.core.memory, tables, "grip")

    @property
    def core(self):
        return self.act.core

    def initial(self):
        return self.act.initial()

    def forward(self, wrist, q, goal, hidden):
        address = goal[:, 24:, None] * goal[:, None, 4:10]
        weights = {
            "core.attention.encoder.appearance.keys": self.hand(
                self.act.core.attention.appearance.keys, address
            ),
            "core.memory": self.grip(self.act.core.memory, address),
        }
        return torch.func.functional_call(self.act, weights, (wrist, q, goal, hidden))


def attach(net, tables):
    if not hasattr(net.brain, "binding") or hasattr(net.brain, "sticker_top"):
        raise ValueError("A catalogue with trained picture binding is required")
    net.brain.prints = LayoutMemory(net.brain.view.appearance.keys, tables, "top")
    net.act = CatalogueACT(net.act, tables)
    return net
