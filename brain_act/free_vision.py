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


def rectangles(mask, radius, split_contacts=False):
    """Split only oversized components. Fit later on the unmodified RGB."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        rect = cv2.minAreaRect(contour)
        w, h = rect[1]
        if min(w, h) < 0.68 * radius:
            continue
        if max(w, h) <= 1.38 * radius:
            yield rect
            continue
        if not split_contacts:
            continue
        component = np.zeros_like(mask)
        cv2.drawContours(component, [contour], 0, 1, -1)
        for shrink in (4, 7, 10):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (shrink * 2 + 1,) * 2)
            inside = cv2.erode(
                component, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
            )
            parts, _ = cv2.findContours(
                inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            squares = []
            for part in parts:
                center, (pw, ph), yaw = cv2.minAreaRect(part)
                size = (pw + shrink * 2, ph + shrink * 2)
                if (
                    min(pw, ph) > 6
                    and min(size) > 0.81 * radius
                    and max(size) < 1.40 * radius
                ):
                    squares.append((center, size, yaw))
            if len(squares) >= 2:
                yield from squares
                break


def candidates(net, rgb, radius):
    logits = net(color(rgb[::2, ::2]))
    mask = logits.argmax(-1).numpy().astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), "uint8"))
    for (x, y), (w, h), angle in rectangles(
        mask, radius, getattr(net, "split_contacts", False)
    ):
        a = angle
        p = np.array([x, y]) * 2
        a = (-np.deg2rad(a) + np.pi / 4) % (np.pi / 2) - np.pi / 4
        # For a perspective view the sides extend toward the optical center.
        # Estimate this offset from excess extent along each rotated axis.
        basis = axes(-np.deg2rad(angle))[:2]
        shift = np.maximum(np.array([w, h]) + 1 - radius, 0)
        outward = basis @ (p - np.array([rgb.shape[1], rgb.shape[0]]) / 2)
        p = p + (np.sign(outward) * shift) @ basis
        yield fit(rgb, p, radius, a, center_sigma=3.0)


def detect(net, eyes, rgb):
    poses = list(candidates(net, rgb, float(eyes.scale[0]) * 0.02))
    if len(poses) < 4 and getattr(net, "full_edges", False):
        from .separation import extra

        # Chunk dense segmentation to bound the temporary working set.
        mask = torch.cat([net(color(strip)).argmax(-1) for strip in np.split(rgb, 6)])
        raw = mask.numpy().astype("uint8")
        poses.extend(extra(raw, rgb, float(eyes.scale[0]) * 0.02, poses))
    if not poses:
        return [], torch.zeros(0, dtype=torch.long)
    crops = [patch(rgb, p, a) for p, a in poses]
    return poses, eyes.appearance(eyes.visual(crops)).argmax(1)
