"""Measure registered print recognition on a later overhead observation after loss."""

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from library_scene import inventory
from pixel_layout import sample, set_cubes
from reference_policy import build
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_unseen import substitute
from training.trio_projection import encode, rows
from training.trio_sources import TrainingSim, art
from training.unseen_coherence import reference
from training.unseen_disappearance import painter
from training.unseen_disengagement import net_state
from training.unseen_grip_data import MODELS
from training.unseen_texture import read

SEED, FIRST = 90620114, 3745401


def setup(env, rig, seed, i):
    rng = np.random.default_rng([seed, i, 8034])
    n = (1, 2, 1, 3, 1, 4, 1, 2)[i % 8]
    ids = inventory(rng, 0, n)
    env.bind(ids)
    env.reset("scatter_0")
    rig.vary(seed, i, shifted=True)
    set_cubes(env, *sample(seed, i))
    for k in CUBES:
        env.data.joint(k + "_free").qpos[2] = 0.01994
    mujoco.mj_forward(env.model, env.data)
    removed = int(rng.choice(np.flatnonzero(ids < 4)))
    later = int(rng.integers(1, 55))
    return ids, removed, later


def top(env):
    return (
        torch.from_numpy(env.frames(["top"])["top"]).permute(2, 0, 1).float()[None]
        / 255
    )


def inventory_result(brain, rgb, where, truth):
    grid, white, optics = brain.adapt.grid(rgb, where)
    collection = torch.tensor([[0.0, 0.0, 1.0]])
    out = brain.scan(brain.adapt.sample(rgb, grid, white), collection)[0]
    parts = set(torch.where(out[6:10] > 0.5)[0].tolist())
    count = int(out[10:].argmax())
    exact = parts == truth and count == len(truth)
    empty = not parts and not count
    return optics, int(exact), int(empty)


@torch.inference_mode()
def run():
    prepare()
    actor = build(net_state(FIRST, "u137-package"))
    brain = actor.brain
    w = read(MODELS / "u137-package.pt")["projections"][0]
    poses = np.load("data/closed/attention.npy", mmap_mode="r")[698:753, 7:13]
    env = TrainingSim()
    logs = []
    try:
        rig = RandomMount(env)
        for g in range(8):
            substitute(env, 0, FIRST + g, painter)
            substitute(env, 1, FIRST + g + 50, art)
            keys = encode(F.linear(rows(reference(FIRST + g, painter)), w))
            brain.view.appearance.keys[48:].copy_(keys)
            for i in range(32 * g, 32 * (g + 1)):
                ids, removed, j = setup(env, rig, SEED, i)
                truth = set(ids[ids < 4].tolist())
                optics, ok, b0 = inventory_result(
                    brain, top(env), brain.adapt.initial(), truth
                )
                env.data.joint(CUBES[removed] + "_free").qpos[2] = -0.730
                env.data.qpos[:6] = poses[j]
                mujoco.mj_forward(env.model, env.data)
                truth.remove(int(ids[removed]))
                _, current, empty = inventory_result(brain, top(env), optics, truth)
                logs.append([len(truth), ok, b0, current, empty, j])
            print("groups", g + 1, flush=True)
    finally:
        env.close()
    r = np.asarray(logs)
    assert r.shape == (256, 6)
    for k in range(4):
        group = r[r[:, 0] == k]
        print(
            "remaining",
            k,
            "n",
            len(group),
            "initial, empty, final, empty",
            group[:, 1:5].sum(0).tolist(),
        )
    correct = r[r[:, 0] == 0, 4].sum()
    false = r[r[:, 0] > 0, 4].sum()
    assert sum(r[:, 0] == 0) == 128
    print(
        "absent",
        correct,
        "false",
        false,
        "passed",
        bool(correct >= 0.95 * 128 and false <= 2),
        flush=True,
    )


if __name__ == "__main__":
    run()
