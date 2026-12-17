"""Offline-only high-clearance labels and paired ACT bench test."""

import itertools

import mujoco
import numpy as np
import torch

from brain_act.radial import Reach
from brain_act.skill_act import SkillACT
from expert.expert import AssemblyExpert
from sim import CUBES, Sim
from task import Goal, cell_xy, prepare_cube
from training.domain_carry import fit_labels
from training.fit_motors import joint_labels
from training.rollin import diagnostics, step


def labels():
    data = np.load("data/transfer/carry.npz")
    s = Sim(render=False)
    s.reset("scatter_0")
    teacher = AssemblyExpert(s, Goal(0, 0, 0, 0))
    y = data["y"]
    try:
        for (r, _, _), a in zip(data["x"], y, strict=True):
            hover = teacher.ik(
                np.r_[teacher.pivot + [r, 0], 0.092],
                None,
                a[90, -1],
                pitch=np.pi / 2 - 0.27,
                roll=a[90, 4],
            )
            if hover is None:
                raise ValueError(f"No label at {r}")
            a[69:101] = joint_labels(a[68], (hover, 23), (a[100], 9))
    finally:
        s.close()
    print("lifts", len(y))
    np.savez_compressed("data/transfer/lift.npz", x=data["x"], y=y)
    return data["x"], y - data["y"]


@torch.inference_mode()
def bench(name):
    """Fixed commanded targets test just the motor head. No scoring a full task."""
    state = torch.load(f"checkpoints/{name}.pt", weights_only=True, mmap=True)["model"]
    reach = Reach()
    net = SkillACT(0).double().eval()
    for prefix, m in [("pick.", net), ("reach.", reach)]:
        m.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
            assign=True,
        )
    s = Sim(render=False)
    shifts = []
    wins = 0
    try:
        for dy, yaw in itertools.product(
            [-0.024, -0.006, 0.006, 0.024], [-0.45, 0.0, 0.45]
        ):
            s.reset("scatter_0")
            target = np.array([0.317, dy])
            positions = [cell_xy(s, 0), cell_xy(s, 1), [0.145, -0.11], target]
            for obj, p in zip(CUBES, positions, strict=True):
                j = s.data.joint(obj + "_free")
                j.qpos[:2] = p
                j.qpos[3:] = [1, 0, 0, 0]
                j.qvel[:] = 0
            mujoco.mj_forward(s.model, s.data)
            if not prepare_cube(s, s.data.body(CUBES[3]), 0, yaw):
                raise ValueError("Invalid fixture")
            origins = np.stack([s.data.body(n).xpos.copy() for n in CUBES[:3]])
            scale = state["eyes.scale"].numpy()
            region, x = reach(reach.camera.numpy() + target * scale, yaw, scale)
            step(s, net.predict([region], x))
            held = diagnostics(s, 3)[3]
            shift = max(
                np.linalg.norm(s.data.body(n).xpos - p) * 1000
                for p, n in zip(origins, CUBES[:3], strict=True)
            )
            wins += int(held and shift <= 2)
            shifts.append(float(shift))
            print(name, dy, yaw, held, round(shift, 3))
    finally:
        s.close()
    print(name, "clean", wins, "/12 max mm", max(shifts))
    return wins, max(shifts)


if __name__ == "__main__":
    fit_labels("S15", "S16", *labels())
    old, maximum = bench("S15")
    new, after = bench("S16")
    if new < 10 or new < old or (new == old and after >= maximum):
        raise SystemExit(1)
