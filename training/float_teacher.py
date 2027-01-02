"""Demonstration geometry and isolated training states. No inference imports."""

import mujoco
import numpy as np

from expert.expert import set_state, smooth
from sim import CELL_CENTERS, CUBES, JOINTS, Sim
from task import face_yaw, on_table, upright, yaw_error

BOUNDS = np.array([[0.188, -0.086], [0.220, 0.086]])


class Demonstrations:
    """Parallel offline solver for identical tabletop translations of wrist poses."""

    def __init__(self):
        s = Sim(render=False, light_render=True)
        s.data.qpos[:6] = 0
        mujoco.mj_forward(s.model, s.data)
        pan, lift, elbow, wrist, roll = s.data.xanchor[
            [s.model.joint(k).id for k in JOINTS[:-1]]
        ]
        self.origin = pan.copy()
        self.lift = lift.copy()
        self.lateral = wrist[1] - pan[1]
        self.distal = roll - wrist
        self.jaw = s.data.site("gripperframe").xpos - roll
        arms = np.array([elbow - lift, wrist - elbow])
        self.angles = np.arctan2(-arms[:, 2], arms[:, 0])
        self.lengths = np.linalg.norm(arms[:, [0, 2]], axis=1)
        self.lo, self.hi = s.model.actuator_ctrlrange.T.copy()
        s.close()

    def move(self, q, shift):
        pan, shoulder, elbow, wrist, roll = q[..., :5].transpose(2, 0, 1)
        a, b = self.angles
        u, v = self.lengths
        pitch = shoulder + elbow + wrist
        cp, sp = np.cos(pitch), np.sin(pitch)
        j = self.jaw
        x = self.lift[0] - self.origin[0]
        dx = self.distal[0] + j[0]

        def tip(r):
            y = self.lateral + self.distal[1] + np.cos(r) * j[1] + np.sin(r) * j[2]
            z = self.distal[2] - np.sin(r) * j[1] + np.cos(r) * j[2]
            return y, z

        dy, dz = tip(roll)
        az = -pan
        radial = (
            x
            + u * np.cos(a + shoulder)
            + v * np.cos(b + shoulder + elbow)
            + cp * dx
            + sp * dz
        )
        height = (
            -u * np.sin(a + shoulder)
            - v * np.sin(b + shoulder + elbow)
            - sp * dx
            + cp * dz
        )
        if shift.shape[-1] == 3:
            height = height + shift[:, :, 2]
        tx = radial * np.cos(az) - dy * np.sin(az) + shift[:, :, 0]
        ty = radial * np.sin(az) + dy * np.cos(az) + shift[:, :, 1]
        bearing = np.arctan2(ty, tx)
        head = az + roll
        for _ in range(7):
            dy, dz = tip(head - az)
            radius = np.sqrt(tx * tx + ty * ty - dy * dy)
            az = bearing - np.arctan2(dy, radius)
        r = radius - x - cp * dx - sp * dz
        h = height + sp * dx - cp * dz
        bend = np.arccos(np.clip((r * r + h * h - u * u - v * v) / (2 * u * v), -1, 1))
        lift = (
            np.arctan2(-h, r) - np.arctan2(v * np.sin(bend), u + v * np.cos(bend)) - a
        )
        second = bend + a - b
        return np.stack([-az, lift, second, pitch - lift - second, head - az], -1)

    def targets(self, base, site):
        delta = site - np.array([0.24, 0])
        alpha = np.array(list(smooth(36)))
        moved = self.move(base[:, 42:78], delta[:, None] * alpha[None, :, None])
        extended = base.copy()
        extended[:, 42:78, :5] = moved
        extended[:, 78:122, :5] = moved[:, -1:, :]
        extended[:, 122:156, :5] += (moved[:, -1:] - base[:, 77:78, :5]) * (
            1 - alpha[:34, None]
        )
        rest = np.abs(extended[:, :, 5]) < 0.001
        extended[:, :, 5][rest] = 0.32
        return extended


def demos():
    raw = np.load("data/hierarchy/motor2.npz")
    coeff = np.linalg.pinv(np.c_[np.ones(len(raw["x"])), raw["x"]]) @ raw["y"].reshape(
        36, len(raw["x"]), -1
    )
    return coeff.reshape(36, 2, 156, 6)


def populate(s, state, c, site):
    set_state(s, state)
    for j, key in enumerate(CUBES):
        if j == c:
            continue
        pos = site + CELL_CENTERS[j] if j < c else [0.50, 0.09 * j]
        q = s.data.joint(key + "_free")
        q.qpos[:] = [*pos, 0.01994, 1, 0, 0, 0]
        q.qvel[:] = 0
    mujoco.mj_forward(s.model, s.data)


def measure(s, c, site, face, yaw):
    body = s.data.body(CUBES[c])
    diff = 1000 * (body.xpos[:2] - site - CELL_CENTERS[c])
    angle = np.rad2deg(yaw_error(face_yaw(body, face), yaw))
    ok = (
        np.linalg.norm(diff) <= 2
        and angle <= 5
        and on_table(s, body)
        and upright(body, face)
    )
    return bool(ok), [*diff, angle]
