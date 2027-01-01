"""Reweight a wrist query using competing hypotheses for all four pieces."""

import torch
from torch import nn
from torch.nn import functional as F


class Comparison(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(26, 40), nn.SiLU(), nn.Linear(40, 24), nn.SiLU()
        )
        self.vote = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 2))

    @staticmethod
    def signals(evidence, fine, heat, prior, prior_score, similarity):
        # piece, feature token, colour/texture channel
        values = torch.stack((evidence, *fine.split(24, dim=-1)), -1).transpose(1, 2)
        top = values.topk(2, dim=-2).values
        score, second = top.unbind(-2)
        incoming = score - score.amax(1, keepdim=True)
        other = score - score.amax(2, keepdim=True)
        rival = F.softmax(score, dim=1)
        available = F.softmax(score, dim=2)
        query = heat[:, :, 0][:, None, :].expand_as(prior)
        length = heat[:, :, 3:].norm(dim=-1)[:, None, :].expand_as(prior)
        aux = torch.stack(
            [
                query / 5,
                length,
                prior,
                prior_score[:, :, None].expand_as(prior),
                (similarity / 5).log1p(),
            ],
            -1,
        )
        return torch.cat(
            [
                (score - 48) / 10,
                (score - second) / 10,
                incoming / 10,
                other / 10,
                rival,
                available,
                rival * available,
                aux,
            ],
            dim=-1,
        )

    def forward(self, x):
        tokens = self.encode(x)
        row = tokens.amax(2, keepdim=True).expand_as(tokens)
        col = tokens.amax(1, keepdim=True).expand_as(tokens)
        logits = self.vote(torch.cat([tokens, row, col], -1))
        return torch.cat([logits[:, :, :, 1].amax(-1, True), logits[:, :, :, 0]], -1)
