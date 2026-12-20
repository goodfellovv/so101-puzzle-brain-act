"""Appearance and spatial adaptation inside each recurrent RGB network."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.neural import (
    Brain,
    Controller,
    LocalBoard,
    NeuralACT,
)
from brain_act.neural import initial as base_initial


class Palette(nn.Module):
    """Learn a pixel response conditioned by the illumination embedding."""

    def __init__(self):
        super().__init__()
        self.basis = nn.Sequential(nn.Linear(3, 12), nn.SiLU())
        self.ink = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 36))
        nn.init.zeros_(self.ink[-1].weight)

    def forward(self, pixels, white):
        base = pixels * white[:, None, :]
        code = (white - 1) * 5
        kernel = self.ink(code) - self.ink(torch.zeros_like(code))
        residual = self.basis((base - 0.5) * 5) @ kernel.reshape(-1, 12, 3)
        return (base + 0.1 * residual).clamp(0, 1)


class Appearance(nn.Module):
    """Infer a fixed view from RGB at reset. Sample each current frame afresh."""

    def __init__(self, region, reference):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.palette = Palette()
        self.region = region
        self.reference = reference
        self.contrast = nn.Sequential(
            nn.Conv2d(3, 1, 1), nn.Sigmoid(), nn.AvgPool2d(4), nn.Flatten()
        )
        h, w = region[1] - region[0], region[3] - region[2]
        self.pose = nn.Linear((h // 4) * (w // 4), 3)
        self.white = nn.Sequential(nn.Linear(3, 48), nn.Tanh(), nn.Linear(48, 3))
        self.flow = nn.Sequential(
            nn.Linear(3, 48), nn.Tanh(), nn.Linear(48, 2 * 24 * 32)
        )
        self.resize = nn.Upsample(size=(240, 320), mode="bilinear", align_corners=True)
        self.register_buffer("base", torch.zeros(1, 240, 320, 2))

    def features(self, x):
        a, b, c, d = self.region
        h = self.contrast(x[:, :, a:b, c:d])
        a, b, c, d = self.reference
        return h, x[:, :, a:b, c:d].mean((2, 3))

    def encode(self, x):
        h, c = self.features(x)
        return torch.cat([self.pose(h), self.white(c)], 1)

    def correct(self, x, code):
        pose, white = code.split(3, 1)
        flow = self.flow(pose).reshape(-1, 2, 24, 32)
        grid = self.base + self.resize(flow).permute(0, 2, 3, 1)
        view = F.grid_sample(
            x,
            grid.expand(x.shape[0], -1, -1, -1),
            mode="bicubic",
            padding_mode="border",
            align_corners=False,
        )
        pixels = view.flatten(2).transpose(1, 2)
        rgb = self.palette(pixels, white)
        return rgb.transpose(1, 2).reshape_as(view)

    def forward(self, x, state):
        z = self.encode(x)
        old, ready = state.split([6, 1], 1)
        code = ready * old + (1 - ready) * z
        return self.correct(x, code), torch.cat([code, torch.ones_like(ready)], 1)


class FlexibleBrain(Brain):
    def __init__(self):
        super().__init__()
        self.board = LocalBoard()
        self.adapt = Appearance((0, 240, 0, 80), (88, 152, 296, 308))

    def forward(self, command, top, history):
        rgb, ref = self.adapt(top, history[-1])
        event, goal, state, gate = super().forward(command, rgb, history[:-1])
        return event, goal, (*state, ref), gate


class FlexibleACT(NeuralACT):
    def __init__(self):
        super().__init__()
        self.adapt = Appearance((80, 240, 0, 240), (14, 56, 60, 115))

    def forward(self, wrist, q, goal, hidden):
        rgb, ref = self.adapt(wrist, hidden[-1])
        action, state = super().forward(rgb, q, goal, hidden[:-1])
        return action, (*state, ref)


class FlexibleController(Controller):
    def __init__(self):
        nn.Module.__init__(self)
        self.brain = FlexibleBrain()
        self.act = FlexibleACT()

    @staticmethod
    def initial():
        brain, motor = base_initial()
        return (*brain, torch.zeros(1, 7)), (*motor, torch.zeros(1, 7))


def load(path):
    net = FlexibleController()
    net.load_state_dict(
        torch.load(path, weights_only=True, map_location="cpu"), assign=True
    )
    return net.eval()
