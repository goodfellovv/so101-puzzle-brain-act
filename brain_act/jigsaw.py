"""Experimental RGB-only puzzle heads. Neither head reads the simulator."""

import torch
from torch import nn
from torch.nn import functional as F


class Upright(nn.Module):
    """Deep Sets predictor. Inputs are four anonymous, upright RGB crops."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU()
        )
        self.slot = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 4))

    def forward(self, rgb):
        x = F.adaptive_avg_pool2d(rgb.flatten(0, 1), 8).reshape(len(rgb), 4, -1)
        x = x - x.mean(1, keepdim=True)
        z = self.encode(torch.cat([x, x.abs()], -1))
        context = z.mean(1, keepdim=True).expand_as(z)
        return self.slot(torch.cat([z, context], -1))


class EdgeAttention(nn.Module):
    """Learn which of the other sides, if any, continues an RGB strip."""

    def __init__(self):
        super().__init__()
        self.link = nn.Sequential(
            nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        self.outside = nn.Sequential(nn.Linear(6, 12), nn.SiLU(), nn.Linear(12, 1))
        ids = torch.arange(16) // 4
        self.register_buffer("same", ids[:, None] == ids[None, :], persistent=False)

    def forward(self, rgb):
        # Clockwise reading along each edge. Pair the second edge in reverse.
        sides = torch.stack(
            [rgb.rot90(i, (-2, -1))[..., :2, :] for i in range(4)], 2
        ).flatten(1, 2)
        strip = F.adaptive_avg_pool2d(sides.flatten(0, 1), (1, 12)).reshape(
            len(rgb), 16, 3, 12
        )
        local = (strip - strip.mean(-1, keepdim=True)).abs()
        scale = torch.cat([local.mean(-1), local.amax(-1)], -1)
        diff = (strip[:, :, None] - strip.flip(-1)[:, None]).abs()
        pair = torch.cat(
            [
                diff.mean(-1),
                diff.amax(-1),
                (scale[:, :, None, :3] - scale[:, None, :, :3]).abs(),
                scale[:, :, None, :3] + scale[:, None, :, :3],
            ],
            -1,
        )
        logits = self.link(pair * 10).squeeze(-1).masked_fill(self.same, -1e4)
        return torch.cat([logits, self.outside(scale * 10)], -1)


class Message(nn.Module):
    """One layer of attention to the four sides of a candidate orientation."""

    def __init__(self, width):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(5 * width, 48), nn.SiLU(), nn.Linear(48, 16), nn.SiLU()
        )

    def forward(self, graph, x):
        neighbors = (graph @ x[:, None]).transpose(1, 2).flatten(2)
        return self.project(torch.cat([x, neighbors], -1))


class RelativePuzzle(nn.Module):
    """One token per crop and quarter turn. First crop defines reference rotation."""

    def __init__(self):
        super().__init__()
        self.edges = EdgeAttention()
        self.first = Message(5)
        self.second = Message(21)
        self.read = nn.Linear(37, 4)
        # Reindex attention heads under a change of viewing direction. No
        # correspondence, slot or preferred order is stored here.
        turns = torch.arange(16).reshape(4, 4)
        directions = torch.stack([turns.roll(-i, 1).flatten() for i in range(4)])
        self.register_buffer("directions", directions, persistent=False)
        self.register_buffer(
            "reference",
            (torch.arange(16) == 0).float().reshape(1, 16, 1),
            persistent=False,
        )

    def place(self, attention):
        side = self.directions
        graph = attention[:, side[:, :, None], side.roll(2, 0)[:, None, :]]
        marker = self.reference.expand(len(attention), -1, -1)
        token = torch.cat([marker, graph.sum(-1).transpose(1, 2)], -1)
        hidden = torch.cat([token, self.first(graph, token)], -1)
        final = torch.cat([hidden, self.second(graph, hidden)], -1)
        return self.read(final).reshape(len(attention), 4, 16)

    def forward(self, rgb):
        return self.place(self.edges(rgb).softmax(-1))


class TablePuzzle(nn.Module):
    """From an entire RGB observation to relative placements for four visible pieces."""

    def __init__(self):
        super().__init__()
        self.propose = nn.Sequential(
            nn.Conv2d(3, 12, 4, padding=1, stride=2),
            nn.SiLU(),
            nn.Conv2d(12, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 3, 1),
        )
        self.pool = nn.MaxPool2d(5, stride=1, padding=2)
        self.puzzle = RelativePuzzle()
        # Positional encodings for dense attention and a square sampling kernel.
        axes = torch.meshgrid(torch.arange(30), torch.arange(40), indexing="ij")
        grid = torch.stack(axes[::-1], -1).flatten(0, 1).float() + 0.5
        kernel = (torch.arange(24) - 11.5) * (3.75 / 24)
        window = torch.stack(torch.meshgrid(kernel, kernel, indexing="xy"), -1)
        self.register_buffer("grid", grid)
        self.register_buffer("window", window)
        self.register_buffer("scale", torch.tensor([20.0, 15.0]))

    def focus(self, low):
        score = self.propose((low - 0.5) * 4)
        weight = score[:, :1]
        local = weight.masked_fill(weight < self.pool(weight), -1e4)
        indices = local.flatten(1).topk(4, dim=-1).indices
        positions = self.grid + score[:, 1:].flatten(2).transpose(1, 2)
        return positions.gather(1, indices[:, :, None].expand(-1, -1, 2))

    def attention_input(self, image):
        return image

    def sample(self, image, attention, window):
        patches = attention[:, :, None, None] + window
        coordinates = patches.flatten(1, 2) / self.scale - 1
        features = F.grid_sample(image, coordinates, align_corners=False)
        return features.unflatten(2, (4, window.shape[0])).transpose(1, 2)

    def extract(self, image):
        attention = self.focus(F.avg_pool2d(image, 4))
        return self.sample(image, attention, self.window), attention

    def forward(self, image):
        tiles, attention = self.extract(image)
        return self.puzzle(tiles), attention


class FinePuzzle(TablePuzzle):
    """A second learned spatial transformer attends to the original RGB."""

    def __init__(self):
        super().__init__()
        wide = (torch.arange(48) - 23.5) / 8
        self.register_buffer(
            "wide", torch.stack(torch.meshgrid(wide, wide, indexing="xy"), -1)
        )
        self.window.mul_(28 / 30)
        self.refine = nn.Sequential(
            nn.Conv1d(3, 12, 5),
            nn.SiLU(),
            nn.Conv1d(12, 12, 3),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(12 * 42, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def adjust(self, views):
        a = views.flatten(0, 1)
        z = torch.stack([a, a.transpose(-1, -2)], 1).flatten(0, 1)
        bands = z[:, :, 13:35].mean(-2)
        return self.refine((bands - 0.5) * 4).view(len(views), 4, 2)

    def extract(self, image):
        shape = self.attention_input(image)
        coarse = self.focus(F.avg_pool2d(shape, 4))
        attention = coarse + self.adjust(self.sample(shape, coarse, self.wide))
        return self.sample(image, attention, self.window), attention


class ContrastPuzzle(FinePuzzle):
    """Robust contrast normalization only on the attention branch."""

    def attention_input(self, image):
        background = F.avg_pool2d(image, 4).flatten(2).median(-1).values
        contrast = (image - background[:, :, None, None]).abs().mean(1, True)
        return (contrast * 12).tanh().expand_as(image)
