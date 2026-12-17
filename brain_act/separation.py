"""Refine connected neural mask regions using the full-resolution edges."""

import cv2
import numpy as np

from .vision import fit


def local_orientation(rgb, p, radius):
    # Four edges of a square are aligned modulo a quarter turn.
    x, y = np.rint(p).astype(int)
    reach = int(radius * 1.52)
    left, top = max(x - reach, 0), max(y - reach, 0)
    patch = rgb[top : y + reach + 1, left : x + reach + 1]
    soft = cv2.GaussianBlur(patch.astype("f"), (7, 7), 1.35)
    dx = cv2.Sobel(soft, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    orient = ((dx + 1j * dy) ** 2).sum(2)
    strength = np.abs(orient)
    row, col = np.indices(strength.shape)
    d = np.hypot(row + top - y, col + left - x)
    w = (d > 0.67 * radius) & (d < 1.46 * radius)
    vote = ((orient * w) ** 2 / np.maximum(strength, 1e-8)).sum()
    return -float(np.angle(vote)) / 4


def extra(mask, rgb, radius, known):
    points = [p for p, a in known]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 2.8 * radius**2:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        m = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.drawContours(m, [contour], 0, 1, -1, offset=(1 - x, 1 - y))
        distance = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        for _ in range(min(4, round(area / (2 * radius) ** 2))):
            _, value, _, at = cv2.minMaxLoc(distance)
            if value < radius * 0.8:
                break
            cv2.circle(distance, at, int(1.54 * radius), 0, -1)
            p0 = np.array(at) + [x - 1, y - 1]
            if any(np.linalg.norm(p0 - p) < radius * 1.5 for p in points):
                continue
            angle = local_orientation(rgb, p0, radius)
            # Approximate parallax of visible side faces at mid-height.
            p, a = fit(
                rgb, p0 + 0.035 * (p0 - [319.5, 239.5]), radius, angle, center_sigma=5.5
            )
            if any(np.linalg.norm(p - q) < radius * 1.65 for q in points):
                continue
            points.append(p)
            yield p, (a + np.pi / 4) % (np.pi / 2) - np.pi / 4
