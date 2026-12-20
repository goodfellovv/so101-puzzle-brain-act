"""Simulation-only changes to optical axes and lights, constant for one episode."""

import mujoco
import numpy as np


def rotation(degrees):
    vec = np.deg2rad(degrees)
    a = np.linalg.norm(vec)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    if a:
        mujoco.mju_axisAngle2Quat(q, vec / a, a)
    return q


def sample(seed, index, mode="both", scale=1.0):
    rng = np.random.default_rng([seed, index, 926539])
    tilt = rng.uniform(-1, 1, (2, 3)) * [[1.5, 1.5, 3], [2.5, 2.5, 3]] * scale
    brightness = rng.uniform(0.75, 1.2)
    temp = rng.uniform(-0.06, 0.06)
    tint = np.array([1.0 + temp, rng.uniform(0.98, 1.02), 1.0 - temp])
    angle = rng.uniform(-30.0, 30.0)
    if mode in ("clean", "light"):
        tilt[:] = 0
    if mode in ("clean", "camera"):
        brightness, angle = 1.0, 0.0
        tint[:] = 1.0
    return {
        "tilt": tilt.tolist(), "brightness": brightness, "tint": tint.tolist(), "azimuth": angle
    }


class Rig:
    """Snapshot the unmodified model. Repeated apply calls never accumulate."""

    def __init__(self, env):
        self.env = env
        m = env.model
        self.ids = [m.camera(n).id for n in ("top", "wrist")]
        self.base = m.cam_quat[self.ids].copy()
        self.dir = m.light_dir.copy()
        self.colors = []
        for key in ("diffuse", "ambient", "specular"):
            for a in (getattr(m, "light_" + key), getattr(m.vis.headlight, key)):
                self.colors.append((a, a.copy()))

    def apply(self, spec):
        m = self.env.model
        for i, j in enumerate(self.ids):
            mujoco.mju_mulQuat(m.cam_quat[j], self.base[i], rotation(spec["tilt"][i]))
        a = np.deg2rad(spec["azimuth"])
        c, t = np.cos(a), np.sin(a)
        m.light_dir[:] = self.dir @ np.array([[c, t, 0], [-t, c, 0], [0, 0, 1]])
        for color, base in self.colors:
            color[:] = base * (spec["brightness"] * np.array(spec["tint"]))
        mujoco.mj_forward(m, self.env.data)
