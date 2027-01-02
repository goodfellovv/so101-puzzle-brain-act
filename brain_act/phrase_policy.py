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


class ByteAttention(nn.Module):
    """Late interaction of local byte features, shared by queries and references."""

    def __init__(self):
        super().__init__()
        self.byte = nn.Embedding(256, 12, padding_idx=0)
        self.filters = nn.Sequential(
            nn.Conv1d(12, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=2),
            nn.SiLU(),
        )
        self.key = nn.Linear(32, 24)
        self.vote = nn.Linear(32, 1)

    def encode(self, text):
        features = self.byte((text * 128).long()).transpose(1, 2)
        return self.filters(features).transpose(1, 2)

    def catalogue(self, examples):
        features = self.encode(examples)
        scores, idx = self.vote(features).squeeze(-1).topk(16, 1)
        selected = features.gather(1, idx[:, :, None].expand(-1, -1, features.size(-1)))
        return F.normalize(self.key(selected), dim=-1), scores.softmax(1)

    def forward(self, text, keys, attention):
        query = F.normalize(self.key(self.encode(text)), dim=-1)
        dots = F.linear(query, keys.flatten(0, 1))
        coverage = dots.amax(1).unflatten(-1, (-1, 16))
        return (coverage * attention).sum(-1)


class LocalPhrases(nn.Module):
    """Scoring layer for one positive command and any number of registered names."""

    def __init__(self, encoder, examples):
        super().__init__()
        self.encoder = encoder
        with torch.no_grad():
            key, vote = encoder.catalogue(examples)
            self.register_buffer("key", key)
            self.register_buffer("vote", vote)

    def forward(self, text):
        scores = self.encoder(text, self.key, self.vote)
        return scores.unflatten(-1, (-1, 4)).amax(-1)
