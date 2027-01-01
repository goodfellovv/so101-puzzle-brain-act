"""Reweight a wrist query using competing hypotheses for all four pieces."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.detail import DetailView
from brain_act.neural import hard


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


class ComparativeView(nn.Module):
    """Compare within every kit at once. No part or collection ordering is preferred."""

    def __init__(self, encoder, vote, field):
        super().__init__()
        self.encoder = encoder
        self.vote = vote
        self.register_buffer("field", field)

    @property
    def appearance(self):
        return self.encoder.appearance

    @property
    def propose(self):
        return self.encoder.propose

    @property
    def positions(self):
        return self.encoder.positions

    def fuse(self, pair):
        return self.encoder.fuse(pair)

    unit = staticmethod(DetailView.unit)

    @staticmethod
    def split_kits(x):
        return x.unflatten(2, (-1, 4)).transpose(1, 2).flatten(0, 1)

    def readings(self, prior, coarse, fine, h, tokens):
        n = len(prior)
        groups = prior.shape[1] // 4
        by_kit = prior.reshape(n * groups, 4, -1)
        nearby = torch.cdist(prior @ tokens, tokens[:, :4])
        return self.vote.signals(
            self.split_kits(coarse[:, :4]),
            self.split_kits(fine),
            h[:, :4].repeat_interleave(groups, dim=0),
            by_kit[:, :, :4],
            by_kit.amax(-1),
            nearby.reshape(n * groups, 4, 4),
        )

    def attend(self, prior, scores):
        output = hard(self.vote(scores)).reshape(len(prior), -1, 5)
        return prior * output[:, :, :1] + F.pad(
            output[:, :, 1:], (0, prior.shape[-1] - 4)
        )

    def revise(self, prior, coarse, fine, h, tokens):
        return self.attend(prior, self.readings(prior, coarse, fine, h, tokens))

    def retrieve(self, frame):
        prior, ix, h, coarse, belief = self.encoder.retrieve(frame)
        tokens = self.positions[ix] + 4 * h[:, :, 1:3]
        fine = DetailView.refine(self, frame, tokens)
        scores = self.readings(prior, coarse, fine, h, tokens)
        if hasattr(self, "visibility"):
            belief = self.visibility(scores).reshape(len(frame), -1, 4, 2)
        return self.attend(prior, scores), ix, h, coarse, belief

    def forward(self, pair):
        return self.retrieve((self.fuse(pair) - 0.55) * 3)
