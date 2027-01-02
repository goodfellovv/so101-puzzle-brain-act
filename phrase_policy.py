"""Experimental byte-level text head for requests from a registered catalogue."""

import torch
from torch import nn
from torch.nn import functional as F


class PhraseEncoder(nn.Module):
    """Shared nonlinear encoder for a prompt and a registered text example."""

    def __init__(self):
        super().__init__()
        self.byte = nn.Embedding(256, 16, padding_idx=0)
        self.filters = nn.Sequential(
            nn.Conv1d(16, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(64, 96, 3, padding=1),
            nn.SiLU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.LayerNorm(96),
        )
        self.project = nn.Linear(96, 96, bias=False)

    def forward(self, text):
        raw = (text * 128).long()
        y = self.filters(self.byte(raw).transpose(1, 2))
        return F.normalize(self.project(y), dim=-1)


class RegisteredPhrases(nn.Module):
    """Target scores for positive requests. No decoding rules or string matching."""

    def __init__(self, encoder, examples):
        super().__init__()
        self.encoder = encoder
        with torch.no_grad():
            self.register_buffer("keys", self.encoder(examples))

    def forward(self, text):
        scores = F.linear(self.encoder(text), self.keys)
        return scores.unflatten(-1, (-1, 4)).amax(-1)
