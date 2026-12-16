"""Dense RGB segmentation and camera registration without scatter anchors."""

import cv2
import numpy as np
import torch
from torch import nn

from .vision import axes, fit, patch


def color(x):
    return (torch.as_tensor(x).float() - 160) / 80


def segmenter():
    return nn.Sequential(
        nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 2)
    )


def candidates(net, rgb, radius):
    logits = net(color(rgb[::2, ::2]))
    mask = logits.argmax(-1).numpy().astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), "uint8"))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        (x, y), (w, h), a = cv2.minAreaRect(contour)
        if min(w, h) < 0.68 * radius or max(w, h) > 1.38 * radius:
            continue
        p = np.array([x, y]) * 2
        a = (-np.deg2rad(a) + np.pi / 4) % (np.pi / 2) - np.pi / 4
        # For a perspective view the sides extend toward the optical center.
        # Estimate this offset from excess extent along each rotated axis.
        basis = axes(-np.deg2rad(cv2.minAreaRect(contour)[2]))[:2]
        shift = np.maximum(np.array([w, h]) + 1 - radius, 0)
        outward = basis @ (p - np.array([rgb.shape[1], rgb.shape[0]]) / 2)
        p = p + (np.sign(outward) * shift) @ basis
        yield fit(rgb, p, radius, a, center_sigma=3.0)


def detect(net, eyes, rgb):
    poses = list(candidates(net, rgb, float(eyes.scale[0]) * 0.02))
    if not poses:
        return [], torch.zeros(0, dtype=torch.long)
    crops = [patch(rgb, p, a) for p, a in poses]
    return poses, eyes.appearance(eyes.visual(crops)).argmax(1)
