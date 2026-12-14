"""Geometry for demonstration generation only. Adapted from so101-puzzle 5d84512."""

import math

import mujoco
import numpy as np

from sim import JOINTS

OPEN = 1.74533
CLOSED = -0.17453


def down_rotation(yaw):
    # Site +X points along the fingers and +Z points from the fixed jaw to the moving jaw.
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(((0.0, -s, c), (0.0, c, s), (-1.0, 0.0, 0.0)))


def solve_ik(model, data, position, yaw, opening, seed, *, pitch=math.pi / 2, roll=None):
    """Solve a gripperframe position and pitch, with a jaw heading or an explicit wrist roll."""
    joints = [model.joint(name) for name in JOINTS]
    qpos = [joint.qposadr[0] for joint in joints]
    data.qpos[qpos] = 0
    mujoco.mj_kinematics(model, data)
    pan, lift, elbow, wrist, roll_anchor = data.xanchor[[joint.id for joint in joints[:-1]]]
    site = data.site("gripperframe")
    wrist_to_roll = roll_anchor - wrist
    site_offset = site.xpos - roll_anchor
    neutral = site.xmat.reshape(3, 3)
    neutral_yaw = math.atan2(neutral[1, 2], neutral[2, 2])
    limits = np.array([model.actuator(name).ctrlrange for name in JOINTS])
    cp, sp = math.cos(pitch), math.sin(pitch)
    desired_roll = roll
    x_world, y_world = position[:2] - pan[:2]
    heading = math.atan2(y_world, x_world)
    azimuth = heading
    for _ in range(1 if desired_roll is not None else 6):
        if desired_roll is None:
            angle = math.remainder(yaw - azimuth - neutral_yaw, math.tau)
            valid = [
                q for q in (angle, angle - math.tau, angle + math.tau) if limits[4, 0] <= q <= limits[4, 1]
            ]
            roll_angle = min(valid, key=lambda q: abs(q - seed[4]), default=angle)
        else:
            roll_angle = desired_roll
        cr, sr = math.cos(roll_angle), math.sin(roll_angle)
        dx = wrist_to_roll[0] + site_offset[0]
        dy = wrist_to_roll[1] + cr * site_offset[1] + sr * site_offset[2]
        dz = wrist_to_roll[2] - sr * site_offset[1] + cr * site_offset[2]
        lateral = wrist[1] + dy - pan[1]
        radial_sq = x_world**2 + y_world**2 - lateral**2
        if radial_sq <= 0:
            return None
        radial = math.sqrt(radial_sq)
        azimuth = heading - math.atan2(lateral, radial)

    # Undo both distal joint offsets before solving the two-link shoulder triangle.
    x = radial - (lift[0] - pan[0]) - cp * dx - sp * dz
    z = position[2] - lift[2] + sp * dx - cp * dz
    upper = (elbow - lift)[[0, 2]]
    lower = (wrist - elbow)[[0, 2]]
    upper_length = math.hypot(*upper)
    lower_length = math.hypot(*lower)
    cosine = (x * x + z * z - upper_length**2 - lower_length**2) / (2 * upper_length * lower_length)
    if abs(cosine) > 1:
        return None
    bend = math.acos(cosine)
    upper_angle = math.atan2(-upper[1], upper[0])
    lower_angle = math.atan2(-lower[1], lower[0])
    arm_root = model.body("base").id
    geom_roots = model.body_rootid[model.geom_bodyid]
    solutions = []
    for angle in (bend, -bend):
        lift_angle = (
            math.atan2(-z, x)
            - math.atan2(lower_length * math.sin(angle), upper_length + lower_length * math.cos(angle))
            - upper_angle
        )
        elbow_angle = angle + upper_angle - lower_angle
        wrist_angle = pitch - lift_angle - elbow_angle
        action = np.array((-azimuth, lift_angle, elbow_angle, wrist_angle, roll_angle, opening))
        if np.any(action < limits[:, 0]) or np.any(action > limits[:, 1]):
            continue
        data.qpos[qpos] = action
        mujoco.mj_fwdPosition(model, data)
        if not any(
            contact.dist < 0 and np.all(geom_roots[contact.geom] == arm_root) for contact in data.contact
        ):
            solutions.append(action)
    return min(solutions, key=lambda action: np.linalg.norm(action - seed), default=None)


def has_grasp(sim, cube):
    """Both jaws touch the selected cube."""
    jaw_bodies = {sim.model.body(name).id for name in ("gripper", "moving_jaw_so101_v1")}
    touching = set()
    for contact in sim.data.contact:
        body1, body2 = sim.model.geom_bodyid[contact.geom]
        if body1 == cube.id:
            touching.add(body2)
        if body2 == cube.id:
            touching.add(body1)
    return jaw_bodies <= touching
