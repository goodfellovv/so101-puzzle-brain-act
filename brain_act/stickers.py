"""Goal-conditioned visual memories for the two RGB networks.

The single-arm controller runs one request at a time. The only addresses used
here are the output of the language network and the face in the brain's goal.
The registered tensors contain visual keys only, no motor or pose targets.
"""

import torch
from torch import nn


def expanded(base, keys):
    if keys.size(0) != 6 or base.shape[1:] != keys.shape[2:]:
        raise ValueError("Incompatible visual memory")
    prefix = base[: -keys.size(1)].unsqueeze(0).expand(6, *base[: -keys.size(1)].shape)
    return torch.cat((prefix, keys), 1).detach()


class StickerACT(nn.Module):
    def __init__(self, act, keys):
        super().__init__()
        self.act = act
        self.register_buffer(
            "hand", expanded(act.core.attention.appearance.keys, keys["hand"])
        )
        self.register_buffer(
            "grip", expanded(act.core.memory, keys["grip"].unsqueeze(1))
        )

    def initial(self):
        return self.act.initial()

    def forward(self, wrist, q, goal, hidden):
        face = goal[:, 4:10].argmax(dim=1)
        weights = {
            "core.attention.encoder.appearance.keys": self.hand[face].squeeze(0),
            "core.memory": self.grip[face].squeeze(0),
        }
        return torch.func.functional_call(self.act, weights, (wrist, q, goal, hidden))


def attach(net, keys):
    if net.act.core.memory.size(0) != 3 or hasattr(net.brain, "binding"):
        raise ValueError("Expected one additional kit with unambiguous commands")
    net.brain.register_buffer(
        "sticker_top", expanded(net.brain.view.appearance.keys, keys["top"])
    )
    net.act = StickerACT(net.act, keys)
    return net
