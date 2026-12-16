"""Visuomotor conditioning in camera-calibrated polar coordinates."""

import numpy as np
import torch
from torch import nn


class Reach(nn.Module):
    def __init__(self):
        super().__init__()
        self.selector = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 3))
        self.register_buffer("origin", torch.zeros(2, dtype=torch.float64))
        self.register_buffer("camera", torch.zeros(2, dtype=torch.float64))
        self.register_buffer("normalization", torch.zeros(3, 2, dtype=torch.float64))

    def forward(self, pixel, rotation, scale):
        delta = (pixel - self.camera.numpy()) / scale - self.origin.numpy()
        radius = np.linalg.norm(delta)
        angle = np.arctan2(delta[1], delta[0])
        relative = (rotation - angle + np.pi / 4) % (np.pi / 2) - np.pi / 4
        mode = int(
            self.selector(
                torch.tensor([(radius - 0.19) * 10], dtype=torch.float32)
            ).argmax()
        )
        center, width = self.normalization[mode].numpy()
        return mode, np.array([(radius - center) / width, angle, relative, 0.0, 0.0])
