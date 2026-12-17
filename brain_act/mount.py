"""Visual registration of a fixed-height overhead camera from parked-arm RGB."""

import cv2
import numpy as np


def balance(image):
    # Median color of the visible tabletop. This assumes a mostly uncovered,
    # uniform work surface and does not assume the presence of a target decal.
    table = np.median(image[::6, ::6], axis=(0, 1))
    return np.array([218, 196, 164], dtype=np.float32) / table.clip(48, 255)


def correct(image, gain):
    lut = np.rint(np.arange(256)[:, None] * gain).clip(0, 255).astype("uint8")
    return cv2.LUT(image, lut[:, None, :])


def silhouette(image):
    # Find black hardware at the near edge. The arm is the largest connected
    # dark object in this part of the overhead camera.
    mask = (image[:, :190].max(2) < 78).astype("uint8")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return np.zeros_like(mask)
    return (labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype("uint8")


def features(rgb):
    mask = silhouette(rgb).astype("float32")
    grid = cv2.resize(mask, (10, 24), interpolation=cv2.INTER_AREA)
    h = cv2.resize(mask, (1, 60), interpolation=cv2.INTER_AREA)
    v = cv2.resize(mask, (38, 1), interpolation=cv2.INTER_AREA)
    return np.concatenate([grid.ravel(), h.ravel(), v.ravel()])


def transform(offset, scale):
    # Map camera pixels to the calibrated frame at the height of the top faces.
    x, y, a = offset
    c, s = np.cos(a), np.sin(a)
    linear = np.array([[c, s], [-s, c]])
    center = np.array([319.5, 239.5])
    return np.column_stack(
        [linear, center - linear @ center + np.array([x, y]) * scale]
    )


def rectify(rgb, offset, scale, fill_border=False):
    m = transform(offset, scale)
    return cv2.warpAffine(
        rgb,
        m,
        (640, 480),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT if fill_border else cv2.BORDER_REPLICATE,
        borderValue=(218, 196, 164),
    )
