"""Neural decisions at the table and in the hand. Use visual memory of occupied cells and the last grasp."""

import torch
from torch import nn
from torch.nn import functional as F


def categorical(*fields):
    return torch.cat([F.one_hot(x, n) for x, n in fields], -1).float()


class Relate(nn.Module):
    def __init__(self):
        super().__init__()
        self.command = nn.Embedding(6, 64)
        self.face = nn.Embedding(6, 64)
        self.rotation = nn.Embedding(4, 64)
        self.attend = nn.TransformerEncoderLayer(
            64, 4, 128, dropout=0.0, batch_first=True
        )
        self.head = nn.Sequential(nn.Linear(192, 192), nn.GELU(), nn.Linear(192, 24))

    def forward(self, goal, observed):
        tokens = torch.stack(
            [self.command(goal), self.face(observed // 4), self.rotation(observed % 4)],
            1,
        )
        return self.head(self.attend(tokens).flatten(1))


class Reasoning(nn.Module):
    def __init__(self, motor_features=36):
        super().__init__()
        self.relate = Relate()
        self.motor = nn.Sequential(
            nn.Linear(motor_features, 128), nn.GELU(), nn.Linear(128, 6)
        )
        self.verify = nn.Sequential(nn.Linear(25, 128), nn.GELU(), nn.Linear(128, 2))
        self.board = nn.Sequential(
            nn.Linear(32, 160),
            nn.GELU(),
            nn.Linear(160, 96),
            nn.GELU(),
            nn.Linear(96, 6),
        )

    def holding(self, goal, observed, cell, last, filled):
        state = self.relate(goal.view(1), observed.view(1)).argmax(1)
        x = categorical(
            (torch.tensor([cell]), 4), (state, 24), (torch.tensor([last]), 4)
        )
        return int(self.motor(torch.cat([x, filled.float()[None]], 1)).argmax())

    def at_table(self, language, occupied, identities):
        goal, scope, first = language
        v = self.verify(
            verification_inputs(goal.repeat(4), torch.arange(4), identities)
        ).argmax(1)
        x = board_inputs(
            scope.view(1),
            first.view(1),
            occupied[None],
            v[None],
            (goal == 6).long().view(1),
        )
        return int(self.board(x).argmax())


def verification_inputs(goal, cell, identity):
    return categorical(
        (goal, 7),
        (cell, 4),
        (identity // 24, 4),
        (identity % 24 // 4, 6),
        (identity % 4, 4),
    )


def board_inputs(scope, first, occupied, correct, reject):
    return torch.cat(
        [
            categorical((scope, 9), (first, 5), (reject, 2)),
            F.one_hot(occupied, 2).flatten(1).float(),
            F.one_hot(correct, 2).flatten(1).float(),
        ],
        1,
    )
