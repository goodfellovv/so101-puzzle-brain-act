"""Overhead DINOv2 classifier and supervised camera heads for the fixed workcell."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .vision import fit, patch, wrist_features


def small_dino():
    from transformers import Dinov2Config, Dinov2Model

    return Dinov2Model(
        Dinov2Config(
            hidden_size=384,
            num_attention_heads=6,
            num_hidden_layers=12,
            image_size=518,
            patch_size=14,
            layer_norm_eps=1e-6,
        )
    )


class Eyes(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.dino = encoder
        self.cluster = nn.Sequential(
            nn.Linear(32 * 24, 64), nn.GELU(), nn.Linear(64, 4)
        )
        self.occupied = nn.Sequential(
            nn.Linear(3 * 6 * 6, 32), nn.GELU(), nn.Linear(32, 2)
        )
        self.appearance = nn.Linear(384 * 5, 96)
        self.wrist = nn.Linear(6, 1, dtype=torch.float64)
        for k, shape in {
            "anchors": (16, 2),
            "scale": (2,),
            "targets": (4, 2),
            "priors": (3, 6),
            "projection": (3, 4),
        }.items():
            self.register_buffer(k, torch.empty(shape, dtype=torch.float64))

    def scene(self, rgb):
        energy = np.abs(rgb.astype("f") - rgb[8, 600]).max(2)
        return torch.from_numpy(
            cv2.resize(energy, (32, 24), interpolation=cv2.INTER_AREA).flatten() / 100
        )

    def cells(self, rgb):
        crops = [
            cv2.resize(
                patch(rgb, p, 0.0)[4:-4, 4:-4], (6, 6), interpolation=cv2.INTER_AREA
            )
            for p in self.targets.numpy()
        ]
        return torch.from_numpy(
            (np.stack(crops) - rgb[8, 600]).reshape(4, -1) / 100
        ).abs()

    def visual(self, crops):
        x = torch.tensor(np.stack(crops)).float().permute(0, 3, 1, 2) / 255.0
        x = F.interpolate(x, (56, 56), mode="bilinear", align_corners=False)
        x = (
            x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        y = self.dino(x).last_hidden_state
        spatial = F.avg_pool2d(y[:, 1:].transpose(1, 2).reshape(len(x), 384, 4, 4), 2)
        return F.normalize(torch.cat((y[:, 0], spatial.flatten(1)), 1))

    def locate(self, rgb):
        group = int(self.cluster(self.scene(rgb)).argmax())
        crops, goals = [], []
        for j in range(4):
            region = 4 * group + j
            anchor = self.anchors[region].numpy()
            p, a = fit(rgb, anchor, float(self.scale[0]) * 0.02)
            crops.append(patch(rgb, p, a))
            goals.append(
                np.r_[(p - anchor) / (self.scale.numpy() * 0.0085), a / 0.145, 0.0, 0.0]
            )
        ids = self.appearance(self.visual(crops)).argmax(1)
        return group, goals, ids

    def hand(self, rgb, mode):
        return torch.from_numpy(
            wrist_features(rgb, self.priors[mode].numpy(), self.projection.numpy())
        )
