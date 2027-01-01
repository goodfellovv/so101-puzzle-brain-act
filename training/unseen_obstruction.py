"""Paired offline motor trials for unexpected contact during an approach."""

from pathlib import Path

import mujoco
import numpy as np
import torch

from floating_scene import remove_tape
from pixel_layout import set_cubes
from reference_policy import load
from sim import CUBES, Sim
from training.auto_reference import angles
from training.kit_data import prepare
from training.neural_priority import SITES
from training.unseen_grip_data import DATA, MODELS


def proposal(act, p, a, q):
    # Training probe only. Use the same ideal attention code in both copies.
    anchor = torch.tensor(p).float()
    ix = (SITES - anchor).norm(dim=1).argmin().view(1, 1)
    offset = (anchor - SITES[ix[0, 0]]) / 0.008
    h = (
        torch.tensor([1.0, *offset.tolist(), np.cos(4 * a), np.sin(4 * a)])
        .view(1, 1, 5)
        .float()
    )
    hot = torch.eye(4)[:1]
    mode, z, _ = act.readout(torch.ones(1, 4, 1), ix, h, hot)
    option = torch.eye(10)[1:2]
    latent = act.condition(
        option, torch.eye(10)[:1], q, mode, z, torch.zeros(1, 1), torch.zeros(1, 2), hot
    )
    return option, act.decoder.queries(latent).view(-1, 6)


def start(env, act, seed, i, move):
    rng = np.random.default_rng([seed, i, 117])
    p = rng.uniform([0.165, -0.095], [0.251, 0.095])
    a = rng.uniform(-np.pi, np.pi)
    axis = a + (i % 2) * np.pi / 2
    displacement = (
        rng.uniform(0.012, 0.023)
        * np.array([np.cos(axis), np.sin(axis)])
        * rng.choice([-1, 1])
    )
    env.reset("scatter_0")
    pos = np.array([p + int(move) * displacement, [0.5, 0.1], [0.5, -0.1], [0.5, 0.0]])
    set_cubes(env, pos, np.zeros(4, dtype=int), [a, 0, 0, 0])
    env.data.qpos[:6] = np.load(Path("data/closed/attention.npy"), mmap_mode="r")[
        752, 7:13
    ]
    mujoco.mj_forward(env.model, env.data)
    lower, upper = env.model.actuator_ctrlrange[env._actuators].T
    q = angles(env)
    option, chunk = proposal(act, p, a, q)
    state, pose = act.servo.select(torch.zeros(1, 48), torch.ones(1, 1), option)
    return lower, upper, q, option, chunk, state, pose


def episode(env, act, seed, i, move):
    lower, upper, q, option, chunk, state, pose = start(env, act, seed, i, move)
    rows = []
    for k in range(180):
        target = pose @ chunk
        env.step(
            np.clip(target[0].numpy().astype(float), lower, upper),
            render=False,
            telemetry=False,
        )
        prev, q = q, angles(env)
        follow, refresh, _ = act.servo(state, target, prev, q)
        state, pose = act.servo.select(follow, refresh, option)
        rows.append(torch.cat([target, prev, q], 1)[0].numpy())
        if refresh.item():
            break
    z = env.data.body(CUBES[0]).xpos[2]
    held = bool(refresh.item() and z > 0.074)
    rows = np.stack(rows)
    jam = bool(
        not refresh.item()
        and np.ptp(rows[-12:, 12:], axis=0).max() < 0.002
        and rows[-1, 5] > 0.4
    )
    return rows, held, jam


@torch.inference_mode()
def measure():
    prepare()
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    act = load(MODELS / "u22.pt").act
    dest = DATA / "u92.npz"
    if dest.exists():
        raise FileExistsError(dest)
    data = {}
    result = []
    try:
        for i in range(24):
            for m in (False, True):
                seq, held, jam = episode(env, act, 512739, i, m)
                data[f"q{i:02d}_{int(m)}"] = seq
                result.append((held, jam, len(seq)))
            print(i, result[-2:], flush=True)
    finally:
        env.close()
    array = np.array(result).reshape(-1, 2, 3)
    np.savez(dest, **data, result=array)
    values = array[:, :, :2].sum(0)
    print(
        "held and jam by group",
        values.tolist(),
        "passed",
        values[0, 0] >= 22 and values[1, 1] >= 6,
    )


if __name__ == "__main__":
    measure()
