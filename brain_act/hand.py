"""Estimate the 24 possible orientations from live wrist RGB alone."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def hand_pixels(image):
    small = cv2.resize(image, (160, 120), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(np.ascontiguousarray(small[6:90, 47:131])).permute(2, 0, 1)


class HandEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(6 * 14 * 14, 128), nn.GELU(), nn.Linear(128, 24)
        )

    def forward(self, rgb):
        p = F.avg_pool2d(rgb.float() / 255.0, 6)
        c = p - p.mean(1, keepdim=True)
        return self.layers(torch.cat([(p - 0.5) * 2, c * 4], 1).flatten(1))
