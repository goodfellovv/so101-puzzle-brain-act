"""Fit an RGB-only camera offset head with supervised simulator extrinsics."""

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from brain_act.mount import balance, correct, features, transform
from sim import Sim

OUT = Path("data/transfer")
cv2.setNumThreads(1)


def collect(full=False):
    s = Sim(light_render=not full)
    records = []
    try:
        for i in range(192 if full else 560):
            rng = np.random.default_rng([870227 if full else 870226, i])
            s.reset("scatter_" + str(i % 4))
            m = s.model
            # A settled reference pose with small residual joint variation.
            s.data.qpos[:5] += rng.uniform(-0.0005, 0.0005, 5)
            s.data.qpos[5] = rng.uniform(0.0, 0.002)
            offset = rng.uniform(-1, 1, 3) * [0.016, 0.016, 0.065]
            x, y, a = offset
            m.camera("top").pos[:2] = [0.20375 + x, 0.00180 + y]
            m.camera("top").quat[:] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
            gain = rng.uniform(0.85, 1.15, 3) * rng.uniform(0.53, 1.21)
            m.light_diffuse[:] = np.array([0.20, 0.19, 0.11, 0.085])[:, None] * gain
            m.vis.headlight.ambient[:] = 0.42 * gain
            m.vis.headlight.diffuse[:] = 0.16 * gain
            mujoco.mj_forward(m, s.data)
            rgb = s.frames(["top"])["top"]
            records.append((features(correct(rgb, balance(rgb))), offset))
    finally:
        s.close()
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        OUT / ("mount-full.npz" if full else "mount.npz"),
        x=np.stack([r[0] for r in records]),
        y=np.stack([r[1] for r in records]),
    )


def metrics(w, b, x, y):
    pred = x @ w + b
    scale = np.array([1544.0, -1544.0])
    pts = np.array([[120, 50, 1], [440, 50, 1], [120, 425, 1], [440, 425, 1]])
    d = []
    for a, z in zip(pred, y, strict=True):
        err = pts @ (transform(a, scale) - transform(z, scale)).T
        d.append(np.linalg.norm(err / scale, axis=1) * 1000)
    print(
        "offset p50,p95,max mm/mm/deg",
        np.percentile(
            np.abs(pred - y) * [1000, 1000, 180 / np.pi], [50, 95, 100], axis=0
        ),
    )
    print("projection mm p50,p95,max", np.percentile(d, [50, 95, 100]))


def fit(full=False):
    sets = [("mount", 480)]
    if full:
        sets.append(("mount-full", 160))
    xx, yy, test = [], [], {}
    for name, n in sets:
        data = np.load(OUT / f"{name}.npz")
        x, y = data["x"].astype(float), data["y"]
        xx.append(x[:n])
        yy.append(y[:n])
        test[name] = (x[n:], y[n:])
    x, y = np.vstack(xx), np.vstack(yy)
    mean = x.mean(0)
    x -= mean
    bias = y.mean(0)
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 1.0e-3, x.T @ (y - bias))
    b = bias - mean @ w
    for name, (u, v) in test.items():
        print(name)
        metrics(w, b, u, v)
    np.savez("checkpoints/S05.npz" if full else "checkpoints/S02.npz", w=w, b=b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    collect(args.full)
    fit(args.full)
