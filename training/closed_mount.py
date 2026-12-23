"""Training-only RGB camera mounts and illumination."""

import mujoco
import numpy as np

from robust_scene import Rig, sample


class RandomMount(Rig):
    def __init__(self, env):
        super().__init__(env)
        self.pose = env.model.cam_pos[self.ids].copy()
        self.axes = np.zeros((2, 3, 3))
        for mat, quat in zip(self.axes, self.base, strict=True):
            mujoco.mju_quat2Mat(mat.ravel(), quat)

    def vary(self, seed, i, shifted=True, train=False):
        rng = np.random.default_rng([seed, i, 192637])
        delta = rng.uniform(-1, 1, (2, 3)) * np.array(
            [[0.002, 0.002, 0.001], [0.0006, 0.0006, 0.0003]]
        )
        if not shifted:
            delta.fill(0)
        self.env.model.cam_pos[self.ids] = (
            self.pose + (self.axes @ delta[..., None])[..., 0]
        )
        spec = sample(seed, i, scale=1.05 if train else 1.0)
        if train and i % 4 == 2:
            spec["brightness"] = rng.uniform(0.7, 1.25)
            spec["azimuth"] = rng.uniform(-40, 40)
        self.apply(spec)
        return spec, delta
