"""Fit release policy on DAgger samples and their local perturbations."""

import mujoco
import numpy as np

from brain_act.chunks import release_features
from expert.expert import smooth
from sim import Sim
from training.calibration import calibrate


def fit(s, w):
    data = [np.load(f"data/place{p}.npz") for p in (0, 8)]
    x = np.vstack([f["x"] for f in data])
    y = np.vstack([f["y"] for f in data])
    poses = calibrate(s)
    groups = np.where(x[:, 3] == 9, x[:, 2], x[:, 3])
    cells = x[:, 1].astype(int) % 4
    # Training-only augmentation of the release labels. Use an empirical correction
    # from the achieved error and teach invariance to along-finger displacement.
    taper = np.r_[
        np.zeros(42),
        list(smooth(36)),
        np.ones(44),
        1 - np.array(list(smooth(36))),
        np.zeros(10),
    ]
    reward = np.full((4, 3, 3), -100.0, dtype="f")
    for cell in range(4):
        for h in (-1, 0, 1):
            xs = []
            ys = []
            for g in (-1, 0, 1):
                sel = (cells == cell) & (groups == g) & (x[:, 4] == h)
                if sel.sum() < 4:
                    continue
                error = x[sel, 12:14]
                reward[cell, g + 1, h + 1] = (
                    (sel.sum() / (6 if cell == 3 else 8) - 1) * 6
                    - 0.05 * x[sel, -1].mean()
                    - 0.08 * np.linalg.norm(np.std(error, axis=0))
                )
                for row, a in zip(x[sel], y[sel]):
                    s.data.qpos[:6] = a[85]
                    mujoco.mj_forward(s.model, s.data)
                    jac = np.empty((3, s.model.nv))
                    mujoco.mj_jacSite(
                        s.model, s.data, jac, None, s.model.site("gripperframe").id
                    )
                    mapping = np.zeros((6, 2))
                    mat = np.vstack([jac[:, :5], [0, 1, 1, 1, 0], [-1, 0, 0, 0, 1]])
                    mapping[:5] = np.linalg.inv(mat)[:, :2] / 1000
                    target = (
                        np.array([1 if cell % 2 else -1, 1 if cell < 2 else -1]) * 0.52
                    )
                    for jitter in (-1.0, 0.0, 1.0):
                        pos = row[5:11].copy()
                        pos[1] += jitter
                        shift = (target - row[12:14]) * 0.86 + np.array(
                            [h, -int(h == 0)]
                        ) * jitter
                        label = a + taper[:, None] * (mapping @ shift)
                        xs.append(release_features(g, pos))
                        ys.append(label)
            if xs:
                X = np.stack(xs)
                reg = np.eye(X.shape[1]) * 0.35
                reg[:3, :3] *= 1e-6
                beta = np.linalg.solve(
                    X.T @ X + reg, X.T @ np.reshape(ys, (len(ys), -1))
                )
                w[f"release{cell}_{h}"] = beta.reshape(len(reg), -1, 6).astype("f")
    w.update(poses, quality=reward)
    return w


if __name__ == "__main__":
    s = Sim(render=False)
    w = fit(s, dict(np.load("checkpoints/H07.npz")))
    print(w["quality"])
    np.savez(
        "checkpoints/P06.npz", **{k: v for k, v in w.items() if not k[0].isdigit()}
    )
    s.close()
