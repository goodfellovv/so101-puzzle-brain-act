"""Goal-conditioned deterministic ACTs. No external actions or reference paths."""

import torch
import torch.nn.functional as F
from torch import nn

# length, discrete factors in the goal, continuous channels, sensory basis width
SPECS = [(145, (17,), 5, 64), (316, (19, 3), 1, 10), (156, (4, 3, 3), 1, 8)]
BLOCK = 16


class SkillACT(nn.Module):
    """Decode a requested skill in parallel. Each query emits BLOCK six-axis actions.

    Categorical tokens carry visual region, target and regrasp information.
    Continuous visual / proprioceptive observations modulate the shared head.
    """

    def __init__(self, index):
        super().__init__()
        self.length, factors, dim, width = SPECS[index]
        self.steps = (self.length + BLOCK - 1) // BLOCK
        self.goal = nn.ModuleList(nn.Embedding(n, 256) for n in factors)
        self.context = nn.Parameter(torch.randn(1, 2, 256))
        self.queries = nn.Parameter(torch.empty(1, self.steps, 256))
        self.decoder = nn.TransformerDecoderLayer(256, 8, 1024, 0.0, batch_first=True)
        self.norm = nn.LayerNorm(256)
        size = 1
        for n in factors:
            size *= n
        self.expand = nn.Linear(256, max(320, int(size * self.steps * 1.35)))
        self.embed = nn.Linear(dim, width)
        self.control = nn.Bilinear(
            self.expand.out_features, 1 + dim + width, BLOCK * 6, bias=False
        )

    def decode(self, goal):
        tokens = torch.stack(
            [layer(x) for layer, x in zip(self.goal, goal.T, strict=True)], 1
        )
        memory = torch.cat([tokens, self.context.expand(len(goal), -1, -1)], 1)
        z = self.decoder(self.queries.expand(len(goal), -1, -1), memory)
        return F.gelu(self.expand(self.norm(z)))

    def sense(self, x):
        return torch.cat([torch.ones_like(x[:, :1]), x, torch.tanh(self.embed(x))], 1)

    def forward(self, goal, x):
        z = self.decode(goal)
        v = self.sense(x)
        # Shared bilinear head. No mode-specific bank of stored chunks.
        out = torch.einsum("bti,oij,bj->bto", z, self.control.weight, v)
        return out.reshape(len(x), -1, 6)[:, : self.length]

    def predict(self, goal, x):
        return (
            self(torch.tensor([goal]), torch.as_tensor(x, dtype=torch.float64)[None])[0]
            .detach()
            .numpy()
        )
