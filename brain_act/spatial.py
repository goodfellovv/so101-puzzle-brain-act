"""Neural subpixel measurements in calibrated overhead RGB windows."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Four orientations of the same sampling window and a shared learned RGB encoder.
AXIS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
D = np.arange(10.0, 53.0)
U = np.linspace(-10.0, 10.0, 15)
GRID = (
    AXIS[:, None, None, :] * D[None, None, :, None]
    + np.roll(AXIS, -1, axis=0)[:, None, None, :] * U[None, :, None, None]
)


def sample(image, anchor):
    p = (anchor + GRID).astype("f")
    a = cv2.remap(image, p.reshape(-1, len(D), 2), None, cv2.INTER_LINEAR)
    return torch.from_numpy(a.transpose(0, 2, 1).copy())


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(6, 12, 5, padding=2, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv1d(12, 8, 5, padding=2, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv1d(8, 1, 1),
        )
        self.read = nn.Linear(60, 3)
        self.register_buffer("grid", torch.tensor(D).float())

    def forward(self, x):
        rgb = x.flatten(0, 1).float() / 255.0
        edges = F.pad(rgb[:, :, 1:] - rgb[:, :, :-1], (0, 1)).abs()
        logits = self.conv(torch.cat((rgb, edges * 3), 1)).squeeze(1)
        means = (logits.softmax(-1) @ self.grid).view(-1, 60)
        return means, logits

    def predict(self, x):
        means, _ = self(x)
        return self.read(means - 31.0)
