"""Subpixel RGB registration and a supervised appearance head for the overhead camera."""

import cv2
import numpy as np

cv2.setNumThreads(1)


def axes(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c], [-c, s], [-s, -c]])


def remap(image, p):
    return cv2.remap(image, p.astype("f"), None, cv2.INTER_LINEAR).astype("f")


def patch(rgb, pixel, yaw):
    grid = np.stack(np.meshgrid(*[np.linspace(-28, 28, 30)] * 2), -1)
    return remap(rgb, pixel + grid @ axes(yaw)[:2])


def fit(rgb, p0, radius, initial_yaw=0.0, center_sigma=None):
    # Accumulate evidence for pairs of parallel edges one side length apart.
    u = np.arange(-15.0, 16.0)
    base = np.array([axes(initial_yaw + z) for z in np.linspace(-0.15, 0.15, 13)])
    grid = (
        p0
        + base[:, :, None, None, :] * (radius + u[None, None, :, None, None])
        + np.roll(base, -1, 1)[:, :, None, None, :] * u[None, None, None, :, None]
    )
    pix = remap(rgb, grid.reshape(-1, len(u), 2)).reshape(*grid.shape[:-1], 3)
    v = np.linalg.norm(pix[:, :, 2:] - pix[:, :, :-2], axis=4).clip(0, 95).sum(3)
    pair = v[:, :2] + v[:, 2:, ::-1]
    if center_sigma is not None:
        pair *= np.exp(-0.5 * (u[None, None, 1:-1] / center_sigma) ** 2)
    row = pair.max(2).sum(1).argmax()
    p = p0 + (pair[row].argmax(1) - 14) @ base[row, :2]
    angle = initial_yaw + (row - 6) * 0.025
    # Refine the four lines jointly with a robust three-parameter fit.
    t = np.linspace(-24, 24, 51)
    for width in (4, 2, 1.3, 1.2):
        n = axes(angle)
        d = np.arange(-5, 5.1, 0.25)
        mid = (
            p + radius * n[:, None] + np.roll(n, -1, axis=0)[:, None] * t[None, :, None]
        )
        points = mid[:, :, None] + n[:, None, None] * d[None, None, :, None]
        y = remap(rgb, points.reshape(-1, len(d), 2))
        strength = np.linalg.norm(y[:, 4:] - y[:, :-4], axis=2).clip(0, 140) * np.exp(
            -0.5 * (d[2:-2] / width) ** 2
        )
        offsets = d[2:-2][strength.argmax(1)]
        design = np.column_stack([n.repeat(len(t), 0), np.tile(t, 4)])
        weight = np.minimum(1, strength.max(1) / 55)
        z = np.zeros(3)
        for _ in range(5):
            w = weight / (1 + ((offsets - design @ z) / 0.6) ** 2)
            z = np.linalg.lstsq(design * w[:, None], offsets * w, rcond=None)[0]
        p += z[:2]
        angle += z[2]
    return p, angle


def observe(rgb, w):
    centers = w["centers"]
    scale, bias = w["projection"]
    p0 = centers * scale + bias
    active = np.abs(rgb.astype("f") - rgb[8, 600]).max(-1) > 14
    evidence = [
        active[y - 18 : y + 18, x - 18 : x + 18].mean()
        for x, y in np.rint(p0).astype(int)
    ]
    cluster = np.argmax(np.reshape(evidence, (4, 4)).sum(1))
    result = []
    for j in range(4):
        k = 4 * cluster + j
        p, a = fit(rgb, p0[k], w["radius"])
        crop = patch(rgb, p, a)
        costs = np.square(w["appearance"] - crop).mean(axis=(-3, -2, -1))
        cube, face, quarter = map(int, np.unravel_index(costs.argmin(), costs.shape))
        result.append((k, (p - bias) / scale, a, cube, face, quarter))
    return result


def wrist_features(rgb, prior, projection):
    """Estimate the in-hand pose using a learned prior and wrist RGB edges.
    Units are millimeters and radians. Projection maps local points to image coordinates.
    """
    import itertools

    xyz = np.array(list(itertools.product([-20.0, 20.0], repeat=3)))
    edges = np.array(
        [(2, 3), (2, 6), (3, 7), (3, 1), (1, 5), (6, 7), (6, 4), (7, 5), (5, 4)]
    )
    u = np.linspace(0.09, 0.91, 26)[None, :, None]
    mean = prior.copy()
    scale = np.array([0.12, 1.3, 0.4, 0.008, 0.009, 0.009])

    def pixels(x):
        rot = cv2.Rodrigues(np.array([-x[4], x[3], x[5]]))[0]
        pts = (xyz @ rot.T + x[:3]) @ projection[:, :3].T + projection[:, 3]
        return pts[:, :2] / pts[:, 2:]

    x = mean.copy()
    for window in (11, 8, 5, 3, 2, 1.5):
        e = pixels(x)[edges]
        length = e[:, 1] - e[:, 0]
        normal = length[:, ::-1] * [1, -1] / np.linalg.norm(length, axis=1)[:, None]
        mid = e[:, :1] + u * length[:, None]
        d = np.arange(-window - 1, window + 1.1, 0.5)
        points = mid[:, :, None] + normal[:, None, None] * d[None, None, :, None]
        y = remap(rgb, points.reshape(-1, len(d), 2))
        strength = np.linalg.norm(y[:, 3:] - y[:, :-3], axis=2).clip(0, 115)
        bins = d[:-3] + 0.75
        weights = strength * np.exp(-0.5 * (bins / window) ** 2)
        offsets = bins[weights.argmax(1)]
        confidence = (weights.max(1) / 65).clip(0, 1)
        cols = []
        for shift in np.diag(scale * 0.01):
            diff = (pixels(x + shift)[edges] - e) * 100
            cols.append(
                ((diff[:, :1] + u * (diff[:, 1:] - diff[:, :1])) * normal[:, None])
                .sum(2)
                .ravel()
            )
        design = np.stack(cols, 1)
        z = np.zeros(6)
        for _ in range(5):
            wt = confidence / (
                1 + ((offsets - design @ z) / max(window * 0.32, 0.75)) ** 2
            )
            z = np.linalg.solve(
                (design.T * wt) @ design + np.eye(6) * 2,
                design.T @ (wt * offsets) + 2 * (mean - x) / scale,
            )
        x += z * scale
    return x
