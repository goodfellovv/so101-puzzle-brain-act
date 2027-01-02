"""Visual features and recurrent opportunities to reconsider an assembly goal."""

import torch
from torch import nn

from brain_act.corrective_policy import ReturnView
from brain_act.neural import mlp


class MotionTokens(nn.Module):
    """Keep local appearance, learned spatial comparison, and both sets of logits."""

    def __init__(self, local, view):
        super().__init__()
        self.local = local
        self.view = view

    def forward(self, current, ref):
        change = (current - ref).abs().mean(1)
        local = self.local.classify[:2](change.flatten(1))
        a = self.local.classify[2](local)
        delta = (current - ref) * 4
        spatial = self.view.encode[:-1](
            torch.cat([(current - 0.5) * 2, (ref - 0.5) * 2, delta, delta.abs()], 1)
        )
        b = self.view.encode[-1](spatial)
        z = torch.cat([a[:, 0:1] - a[:, 1:2], b[:, 0:1] - b[:, 1:2]], 1)
        return torch.cat(
            [(z / 6).tanh(), z.tanh(), (local / 4).tanh(), (spatial / 4).tanh()], 1
        )


class MotionOpportunity(nn.Module):
    def __init__(self):
        super().__init__()
        self.sense = nn.Sequential(
            nn.Linear(84, 32), nn.SiLU(), nn.Linear(32, 8), nn.Tanh()
        )
        self.gru = nn.GRU(13, 16, batch_first=True)
        self.head = mlp(16, 24, 2)

    def forward(self, sequence, hidden):
        features = self.sense(sequence[..., :84])
        tokens = torch.cat([features, sequence[..., :4], sequence[..., 84:]], -1)
        out, state = self.gru(tokens, hidden[None])
        return self.head(out), state[0]


class DualHistory(nn.Module):
    width = 32

    def __init__(self, short, long):
        super().__init__()
        self.short = short
        self.long = long
        self.score = nn.Sequential(nn.Linear(41, 32), nn.SiLU(), nn.Linear(32, 2))

    def features(self, sequence, hidden):
        h1, h2 = hidden.split(16, 1)
        features = self.short.sense(sequence[..., :84])
        tokens = torch.cat([features, sequence[..., :4], sequence[..., 84:]], -1)
        a, s1 = self.short.gru(tokens, h1[None])
        evidence = torch.cat(
            [torch.sigmoid(7.5 * sequence[..., 1:2]), sequence[..., 84:]], -1
        )
        b, s2 = self.long.gru(evidence, h2[None])
        x = torch.cat(
            [
                a,
                b,
                self.short.head(a).softmax(-1),
                self.long.head(b).softmax(-1),
                sequence[..., :4],
                sequence[..., 84:],
            ],
            -1,
        )
        return x, torch.cat([s1[0], s2[0]], 1)

    def forward(self, sequence, hidden):
        features, out = self.features(sequence, hidden)
        return self.score(features), out


def attach(brain, weights):
    view = ReturnView()
    view.load_state_dict(weights["view"], assign=True)
    short = MotionOpportunity()
    short.load_state_dict(weights["short"], assign=True)
    brain.idle = MotionTokens(brain.idle, view)
    gate = DualHistory(short, brain.opportunity)
    gate.score.load_state_dict(weights["score"], assign=True)
    brain.opportunity = gate
