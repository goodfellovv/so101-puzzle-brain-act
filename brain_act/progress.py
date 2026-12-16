"""Sensor features for the learned within-skill continuation head."""

import cv2
import numpy as np
import torch
from torch import nn


def windows(actions):
    return np.array_split(actions, (len(actions) + 47) // 48)


def snapshot(obs):
    images = [
        cv2.resize(img, (48, 36), interpolation=cv2.INTER_AREA).astype(float) / 255
        for img in (obs.top, obs.wrist)
    ]
    return obs.joints, np.stack(images)


def changes(start, end, command):
    before, initial = start
    now, latest = end
    diff = np.abs(initial - latest)
    return torch.tensor(
        np.r_[
            np.abs(now - before),
            np.abs(now - command),
            diff.mean((1, 2, 3)) * 100,
            diff.max((1, 2, 3)),
        ],
        dtype=torch.float32,
    )


def progress_net():
    return nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 2))
