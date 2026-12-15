"""Language + object tokens to high-level actions. No transition or geometry tables."""

import torch
import torch.nn.functional as F
from torch import nn


def text_vector(command):
    data = torch.tensor(list(command.lower().strip().encode("utf-8")))
    return torch.bincount(data, minlength=256).float().sqrt()


class Grounding(nn.Module):
    def __init__(self):
        super().__init__()
        self.language = nn.Linear(256, 64)
        self.face = nn.Embedding(6, 64)
        self.quarter = nn.Embedding(4, 64)
        self.region = nn.Embedding(16, 64)
        self.block = nn.TransformerEncoderLayer(64, 4, 128, 0.0, batch_first=True)
        self.read = nn.Sequential(nn.Linear(4 * 64, 256), nn.GELU(), nn.Linear(256, 24))

    def forward(self, text, appearance, region):
        tokens = torch.stack(
            [
                self.language(text),
                self.face(appearance // 4),
                self.quarter(appearance % 4),
                self.region(region),
            ],
            1,
        )
        return self.read(self.block(tokens).flatten(1))


class Sequence(nn.Module):
    """Learned orientation memory. Advance it only for predicted regrasp actions."""

    def __init__(self):
        super().__init__()
        self.start = nn.Embedding(4 * 24, 96)
        self.gru = nn.GRUCell(3, 96)
        self.action = nn.Linear(96, 6)

    def advance(self, hidden, action):
        return self.gru(F.one_hot(action, 3).float(), hidden)


class Executive(nn.Module):
    def __init__(self):
        super().__init__()
        self.ground = Grounding()
        self.sequence = Sequence()
        self.gate = nn.Sequential(nn.Linear(10, 64), nn.GELU(), nn.Linear(64, 7))
        self.match = nn.Sequential(nn.Linear(8, 48), nn.GELU(), nn.Linear(48, 2))

    def select(self, ids, cell):
        encoded = torch.cat(
            [F.one_hot(ids // 24, 4), F.one_hot(torch.full_like(ids, cell), 4)], 1
        )
        return int(self.match(encoded.float()).softmax(1)[:, 1].argmax())

    def start(self, command, identity, region, cell):
        text = text_vector(command)
        state = self.ground(
            text[None], torch.tensor([identity % 24]), torch.tensor([region])
        ).argmax(1)
        return self.sequence.start(state + 24 * cell)
