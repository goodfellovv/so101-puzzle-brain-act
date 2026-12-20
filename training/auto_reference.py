"""Generate demonstrations for grasp research. Never imported by the student policy."""

import time
from pathlib import Path

import numpy as np
import torch

from brain_act.floating import load
from floating_scene import remove_tape
from pixel_layout import layout
from pixel_render import PixelSim
from robust_scene import Rig, sample
from sim import CUBES
from task import COMMANDS

SOURCE = Path("checkpoints/float/policy.pt")
DATA = Path("data/autonomous")
OUT = Path("checkpoints/autonomous")
DEMO_SEED = 472916
VALID_SEED = 318579


def setup():
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    torch.manual_seed(71021)
    DATA.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)


def scene(env, rig, seed, i):
    layout(env, seed, i, list(COMMANDS)[i % 6])
    rig.apply(sample(seed, i))
    return env.data.body(CUBES[i % 4]).xpos.copy()


def image(env):
    return (
        torch.from_numpy(env.frames(["wrist"])["wrist"]).permute(2, 0, 1)[None].float()
        / 255
    )


def angles(env):
    return torch.tensor(env.data.qpos[env._joint_qpos], dtype=torch.float32)[None]


def target(i):
    return torch.cat(
        [
            torch.eye(4)[i % 4],
            torch.eye(6)[i % 6],
            torch.eye(4)[0],
            torch.eye(8)[i % 4],
            torch.tensor([0.206, 0.0]),
        ]
    )[None]


def step(env, u):
    env.step(
        u[0].numpy().astype(float).clip(*env.model.actuator_ctrlrange.T),
        render=False,
        telemetry=False,
    )


@torch.inference_mode()
def baseline():
    setup()
    model = load(SOURCE)
    s = PixelSim()
    rig = Rig(s)
    remove_tape(s)
    start = time.monotonic()
    try:
        for i in range(8):
            origin = scene(s, rig, DEMO_SEED, i)
            g = target(i)
            mem = model.initial()[1]
            rows = []
            for _ in range(225):
                w, q = image(s), angles(s)
                a, mem = model.act(w, q, g, mem)
                step(s, a)
                d = s.data.body(CUBES[i % 4]).xpos - origin
                rows.append(
                    np.r_[
                        q[0],
                        a[0],
                        d,
                        mem[0].argmax().item(),
                        mem[2][0],
                        model.act.wrist(w[:, :, ::2, ::2])[0],
                    ]
                )
            trace = np.array(rows)
            print(
                i,
                "lift mm",
                round(d[2] * 1000, 2),
                "ok",
                bool(d[2] > 0.06),
                "gap",
                round(float(q[0, -1]), 3),
                "s",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            np.save(DATA / f"demo{i}.npy", trace)
    finally:
        s.close()


def held(s, i, origin):
    from expert.kinematics import has_grasp

    cube = s.data.body(CUBES[i % 4])
    dz = float(cube.xpos[2] - origin[2])
    return bool(has_grasp(s, cube) and dz >= 0.04), round(dz * 1000, 3)


def confirm():
    from sim import Sim

    setup()
    env = Sim(render=False, light_render=True)
    rig = Rig(env)
    remove_tape(env)
    count = 0
    try:
        for i in range(8):
            origin = scene(env, rig, DEMO_SEED, i)
            series = np.load(DATA / f"demo{i}.npy")
            for obs in series:
                np.testing.assert_array_equal(
                    env.data.qpos[env._joint_qpos].astype("f"), obs[:6]
                )
                step(env, torch.tensor(obs[6:12])[None])
            start, z = held(env, i, origin)
            for _ in range(15):
                env.advance(telemetry=False)
            end, after = held(env, i, origin)
            count += int(start and end)
            print(i, "before", start, z, "after", end, after, flush=True)
        print("held", count, "/ 8", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    baseline()
