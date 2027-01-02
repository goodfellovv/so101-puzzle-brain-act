"""Neural binding of a spoken picture name to one of several registered kits."""

import torch
from torch import nn


class NameEvidence(nn.Module):
    """Exchangeable choice across matching pictures with a learned abstention logit."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(5, 24), nn.SiLU(), nn.Linear(24, 12))
        self.select = nn.Sequential(nn.Linear(25, 24), nn.SiLU(), nn.Linear(24, 1))
        self.abstain = nn.Sequential(nn.Linear(12, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, name, presence):
        address = name.unsqueeze(-1)
        features = torch.cat([address, presence.sort(-1).values], -1)
        tokens = self.encode(features) * address
        context = tokens.sum(1)
        y = torch.cat([address, tokens, context[:, None].expand_as(tokens)], -1)
        scores = self.select(y).squeeze(-1)
        return torch.cat([scores, self.abstain(context)], 1)


class PictureBinding(nn.Module):
    """Match one recognized name to visual evidence from all its reference cards."""

    def __init__(self, names, weights):
        super().__init__()
        self.vote = NameEvidence()
        self.vote.load_state_dict(weights, assign=True)
        # Registration builds one multi-hot embedding per name, outside execution.
        names = names.unflatten(0, (-1, 4))
        shared = (names[:, None] == names[None, :]).flatten(2).all(-1)
        self.register_buffer("aliases", shared.to(dtype=names.dtype))

    def forward(self, request, evidence):
        return self.vote(request @ self.aliases, evidence.repeat_interleave(6, dim=1))
