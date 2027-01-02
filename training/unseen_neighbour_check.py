"""U235. Paired grasp diagnostics on identical four-body physical scenes."""

import mujoco
import numpy as np
import torch

from brain_act.neural import hard
from pixel_layout import sample, set_cubes
from sim import CUBES
from training.auto_reference import angles
from training.kit_data import prepare
from training.rollin import diagnostics
from training.unseen_approach import RECORD, check, latent, load_base
from training.unseen_carry_contacts import Replay
from training.unseen_clearance import MODEL, keys
from training.unseen_exit import tick
from training.unseen_grip_data import DATA
from training.unseen_texture import read

SEED = 4163921


def examples():
    centers, turns, layout = [], [], []
    for i in range(128):
        xy, face, yaw = sample(SEED, i)
        rng = np.random.default_rng([SEED, i, 57])
        j = int(np.linalg.norm(xy - [0.0388353, 0], axis=1).argmax())
        noise = int(i % 4 != 0)
        centers.append(xy[j] + noise * rng.normal(0, 0.0015, 2))
        turns.append(yaw[j] + noise * rng.normal(0, np.deg2rad(2)))
        layout.append((xy, face, yaw, j))
    return np.array(centers), np.array(turns), layout


def trial(env, act, limits, chunk, layout, start):
    env.reset("scatter_0")
    xy, face, yaw, j = layout
    set_cubes(env, xy, face, yaw)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    env.data.qpos[:6] = start
    mujoco.mj_forward(env.model, env.data)
    idx = np.array([env.model.body(name).id for i, name in enumerate(CUBES) if i != j])
    p0 = env.data.xpos[idx].copy()
    highest = 0.0
    option = torch.eye(10)[1:2]
    state, pose = act.servo.select(torch.zeros(1, 48), torch.ones(1, 1), option)
    memory = None
    q = angles(env)
    jam = finished = False
    for k in range(170):
        target, nxt, follow, refresh = tick(env, act, limits, q, chunk, state, pose)
        highest = max(highest, (env.data.xpos[idx, 2] - p0[:, 2]).max() * 1000)
        signal, memory = act.history(target[:, None], q[:, None], nxt[:, None], memory)
        q = nxt
        if hard(signal[:, 0])[0, 1].item():
            jam = True
            break
        if refresh.item():
            finished = True
            break
        state, pose = act.servo.select(follow, refresh, option)
    d, _, _, held = diagnostics(env, j)
    drift = np.linalg.norm(env.data.xpos[idx] - p0, axis=1).max() * 1000
    return [
        int(held and finished),
        k + 1,
        int(jam),
        *d,
        highest,
        drift,
        int(highest >= 5 or drift > 2),
    ]


def report(rows):
    won = rows[:, :, 0].astype(bool)
    common = won.all(1)
    n = won.sum(0)
    disturbed = rows[:, :, -1].sum(0).astype(int)
    print(
        "held",
        n,
        "common",
        common.sum(),
        "disturbed",
        disturbed,
        "alarm",
        rows[:, :, 2].sum(0),
        flush=True,
    )
    depth = np.abs(rows[common, :, 4])
    tail = np.quantile(depth, 0.95, axis=0)
    print(
        "p95 abs depth",
        tail,
        "max foreign lift",
        rows[:, :, -3].max(0),
        "max drift",
        rows[:, :, -2].max(0),
        flush=True,
    )
    ok = (
        n[1] >= max(n[0], 0.9 * len(rows))
        and disturbed[1] <= min(0.8 * disturbed[0], disturbed[0] - 2)
        and tail[1] <= tail[0] + 0.7
    )
    print("passed", bool(ok), flush=True)


@torch.inference_mode()
def run():
    prepare()
    dest = DATA / "u235.npy"
    assert not dest.exists()
    env = Replay()
    act = load_base()
    try:
        limits = env.model.actuator_ctrlrange[env._actuators].T
        p, yaw, layout = examples()
        x, _ = latent(act, p, yaw, SEED)
        prior, variant = act.decoder.queries.weight, read(MODEL)
        check(prior, variant, keys())
        chunks = [(x @ m.T).reshape(len(x), -1, 6) for m in (prior, variant)]
        start = np.load(RECORD, mmap_mode="r")[752, 7:13]
        pairs = []
        for i, scene in enumerate(layout):
            pairs.append(
                [trial(env, act, limits, batch[i], scene, start) for batch in chunks]
            )
            if (i + 1) % 16 == 0:
                v = np.array(pairs)
                print(
                    "pairs",
                    i + 1,
                    "held",
                    v[:, :, 0].sum(0),
                    "disturbances",
                    v[:, :, -1].sum(0),
                    flush=True,
                )
    finally:
        env.close()
    values = np.asarray(pairs)
    np.save(dest, values)
    report(values)


if __name__ == "__main__":
    run()
