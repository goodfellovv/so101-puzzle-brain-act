"""U215. Offline physics comparison, controlling the noise entering both decoders."""

import mujoco
import numpy as np
import torch

from brain_act.neural import hard
from floating_scene import remove_tape
from pixel_layout import sample, set_cubes
from sim import Sim
from training.auto_reference import angles
from training.kit_data import prepare
from training.rollin import diagnostics
from training.unseen_approach import MODEL, RECORD, check, keys, latent, load_base
from training.unseen_exit import tick
from training.unseen_grip_data import DATA
from training.unseen_texture import read

SEED = 8410571


def examples():
    centers, angles, layout = [], [], []
    for i in range(96):
        xy, face, yaw = sample(SEED, i)
        rng = np.random.default_rng([SEED, i, 22])
        rank = 3 if i < 64 else i % 4
        j = np.linalg.norm(xy - [0.0388353, 0], axis=1).argsort()[rank]
        pos = xy[j]
        a = yaw[j]
        noise = 0 if i % 4 == 0 else 1
        centers.append(pos + noise * rng.normal(0, 0.0015, 2))
        angles.append(a + noise * rng.normal(0, np.deg2rad(2)))
        layout.append((pos, a, face[j]))
    return np.array(centers), np.array(angles), layout


def trial(env, act, limits, chunk, layout, start):
    env.reset("scatter_0")
    pos, a, side = layout
    set_cubes(
        env,
        np.array([pos, [0.5, 0.1], [0.5, -0.1], [0.5, 0]]),
        [side, 0, 0, 0],
        [a, 0, 0, 0],
    )
    env.data.qpos[:6] = start
    mujoco.mj_forward(env.model, env.data)
    option = torch.eye(10)[1:2]
    state, pose = act.servo.select(torch.zeros(1, 48), torch.ones(1, 1), option)
    memory = None
    q = angles(env)
    jam = False
    finished = False
    for k in range(170):
        target, nxt, follow, refresh = tick(env, act, limits, q, chunk, state, pose)
        signal, memory = act.history(target[:, None], q[:, None], nxt[:, None], memory)
        q = nxt
        if hard(signal[:, 0])[0, 1].item():
            jam = True
            break
        if refresh.item():
            finished = True
            break
        state, pose = act.servo.select(follow, refresh, option)
    d, _, _, held = diagnostics(env, 0)
    return [
        int(held and finished),
        k + 1,
        int(jam),
        *d,
        env.data.body("cube_0").xpos[2] * 1000,
    ]


def report(values):
    won = values[:, :, 0].astype(bool)
    nominal = np.arange(len(won)) % 4 == 0
    common = won.all(1)
    depth = np.abs(values[common, :, 4])
    tail = np.quantile(depth, 0.95, axis=0)
    gain = np.diff(won.sum(0))[0]
    for name, g in [
        ("all", np.ones(len(won), bool)),
        ("nominal", nominal),
        ("outer", np.arange(len(won)) < 64),
    ]:
        print(
            name,
            g.sum(),
            "success",
            won[g].sum(0),
            "alarm",
            values[g, :, 2].sum(0),
            flush=True,
        )
    print(
        "gained",
        int((~won[:, 0] & won[:, 1]).sum()),
        "lost",
        int((won[:, 0] & ~won[:, 1]).sum()),
        "common",
        int(common.sum()),
        "p95 depth",
        tail,
        flush=True,
    )
    ok = gain >= 3 and np.diff(won[nominal].sum(0))[0] >= 0 and tail[1] <= tail[0] + 0.7
    print("passed", bool(ok), flush=True)


@torch.inference_mode()
def run():
    prepare()
    dest = DATA / "u215.npy"
    assert not dest.exists()
    env = Sim(render=False, light_render=True)
    act = load_base()
    try:
        remove_tape(env)
        limits = env.model.actuator_ctrlrange[env._actuators].T
        p, yaw, layout = examples()
        x, _ = latent(act, p, yaw, SEED)
        prior, variant = act.decoder.queries.weight, read(MODEL)
        check(prior, variant, keys())
        chunks = [(x @ m.T).reshape(len(x), -1, 6) for m in (prior, variant)]
        start = np.load(RECORD, mmap_mode="r")[752, 7:13]
        pairs = []
        for i, sample_setup in enumerate(layout):
            pairs.append(
                [
                    trial(env, act, limits, batch[i], sample_setup, start)
                    for batch in chunks
                ]
            )
            if (i + 1) % 12 == 0:
                print(i + 1, np.array(pairs)[:, :, 0].sum(0), flush=True)
    finally:
        env.close()
    values = np.asarray(pairs)
    np.save(dest, values)
    report(values)


if __name__ == "__main__":
    run()
