"""Neural image retrieval over an appearance memory. Only pixel observations at inference."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.neural import SceneTokens


class PictureAttention(nn.Module):
    """Match a receptive field to learned keys with shared quarter-turn pooling."""

    def __init__(self, kits=2):
        super().__init__()
        self.register_buffer("windows", torch.zeros(4, 5, 81, 2))
        self.keys = nn.Parameter(torch.zeros(kits * 24, 243))
        self.temp = nn.Parameter(torch.tensor(70.0))

    @staticmethod
    def encode(raw):
        x = raw.reshape(*raw.shape[:-1], 3, 81)
        return F.normalize((x - 0.35 * x.mean(-1, True)).flatten(-2), dim=-1)

    def query(self, frame, attention):
        windows = attention[:, :, None, None, None, :] + self.windows
        grid = (windows.flatten(2, 4) - 79.5) / 80
        rgb = F.grid_sample(frame, grid, align_corners=False)
        z = rgb.unflatten(-1, (4, self.windows.shape[1], 81)).permute(0, 2, 3, 4, 1, 5)
        return self.encode(z.flatten(-2))

    def classify(self, query):
        raw = F.linear(query, F.normalize(self.keys, dim=-1)) * self.temp
        return (
            raw.amax(-2)
            .transpose(-1, -2)
            .unflatten(-2, (self.keys.shape[0] // 6, 6))
            .flatten(-2)
        )

    def forward(self, frame, attention):
        return self.classify(self.query(frame, attention))


class CatalogueView(SceneTokens):
    """A shared visual vocabulary for both cameras. The first four peaks are unordered."""

    def __init__(self, kits=2):
        super().__init__()
        del self.identify
        self.appearance = PictureAttention(kits)
        self.register_buffer("positions", torch.zeros(1156, 2))
        self.local = nn.MaxPool2d(5, stride=1, padding=2)

    def retrieve(self, frame):
        dense = self.propose(frame)
        heat = dense[:, :1]
        peaks = (
            heat.masked_fill(heat < self.local(heat), -1e4)
            .flatten(1)
            .topk(4, 1)
            .indices
        )
        index = torch.cat([peaks, heat.flatten(1).topk(24, 1).indices], 1)
        features = (
            dense.flatten(2)
            .transpose(1, 2)
            .gather(1, index[:, :, None].expand(-1, -1, 5))
        )
        attention = self.positions[index] + 4 * features[:, :, 1:3]
        identity = self.appearance(frame, attention)
        evidence = (
            identity.flatten(-2)
            .log_softmax(-1)
            .unflatten(-1, (identity.shape[2], 24))
            .logsumexp(-1)
        )
        weights = (features[:, :, :1] + 3 * evidence).transpose(1, 2)
        attention = (weights * 8).softmax(-1)
        if hasattr(self, "evidence"):
            attention = self.evidence.combine(
                attention, Inventory.signals(features, identity)
            )
        return (
            attention,
            index,
            features,
            identity,
            evidence[:, :4].exp(),
        )

    def forward(self, pair):
        return self.retrieve((self.fuse(pair) - 0.55) * 3)


class Inventory(nn.Module):
    """Learn which distinct fragments are present, including matches to hidden faces."""

    def __init__(self):
        super().__init__()
        self.vote = nn.Sequential(
            nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU()
        )
        self.presence = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        self.count = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 5))

    @staticmethod
    def signals(vision, identity):
        score = identity.amax(-1)
        p = score.softmax(-1)
        relative = score - score.amax(-1, True)
        magnitudes = vision[:, :, 3:].norm(dim=-1, keepdim=True)
        quality = vision[:, :, :1].expand_as(score)
        return torch.stack(
            [
                p,
                relative / 10,
                (score - 50) / 10,
                quality / 3,
                quality.sigmoid() * p,
                magnitudes.expand_as(p),
            ],
            -1,
        )

    def decode(self, signals):
        tokens = self.vote(signals)
        summary = torch.cat([tokens.amax(1), tokens.mean(1)], -1)
        logit = (
            self.presence(summary).squeeze(-1).unflatten(-1, (signals.shape[2] // 4, 4))
        )
        number = self.count(logit.sigmoid().sort(-1).values)
        return logit, number

    def forward(self, vision, identity):
        return self.decode(self.signals(vision, identity))


class ContextInventory(Inventory):
    """Compare visual evidence among fragments and across collections."""

    def __init__(self):
        super().__init__()
        self.attend = nn.Linear(32, 48)
        self.consensus = nn.Sequential(nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, 1))

    def decode(self, signals):
        vote = self.vote(signals)
        summary = torch.cat([vote.amax(1), vote.mean(1)], -1)
        query, key, value = self.attend(summary).chunk(3, -1)
        context = ((query @ key.transpose(-2, -1)) * 0.25).softmax(-1) @ value
        peers = (
            summary.unflatten(1, (signals.shape[2] // 4, 4))
            .mean(2, True)
            .expand(-1, -1, 4, -1)
            .flatten(1, 2)
        )
        detail = self.consensus(torch.cat([summary, context, peers], -1))
        logits = (
            (self.presence(summary) + detail)
            .squeeze(-1)
            .unflatten(-1, (signals.shape[2] // 4, 4))
        )
        return logits, self.count(logits.sigmoid().sort(-1).values)


class VisibleAttention(PictureAttention):
    """Learn which pixels support the similarity between a glimpse and a template."""

    def __init__(self, kits=2):
        super().__init__(kits)
        self.visible = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 1))

    def encode(self, raw):
        x = raw.unflatten(-1, (3, 81))
        weight = self.visible(x.transpose(-1, -2)).sigmoid().transpose(-1, -2)
        mean = (x * weight).sum(-1, True) / weight.sum(-1, True).clamp_min(1)
        return torch.cat([(x - 0.35 * mean).flatten(-2), weight.squeeze(-2)], -1)

    def classify(self, query):
        pixels, mask = query.split([243, 81], -1)
        weights = torch.cat([mask, mask, mask], -1)
        memory = F.normalize(self.keys, dim=-1)
        corr = F.linear(pixels * weights, memory)
        norm = (pixels.square() * weights).sum(-1, True)
        energy = F.linear(weights, memory.square())
        raw = self.temp * corr * torch.rsqrt((norm * energy).clamp_min(0.1))
        return (
            raw.amax(-2)
            .transpose(-1, -2)
            .unflatten(-2, (self.keys.shape[0] // 6, 6))
            .flatten(-2)
        )


class Evidence(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, signals):
        return super().forward(signals).squeeze(-1).transpose(1, 2)

    def combine(self, attention, signals):
        prior = attention.clamp_min(1e-32).log()
        return (prior + 4 * F.logsigmoid(self(signals))).softmax(-1)
