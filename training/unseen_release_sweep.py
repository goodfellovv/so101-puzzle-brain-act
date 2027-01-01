"""Offline U30. Fork held training cubes at contact to test new release labels."""

import mujoco
import numpy as np
import torch

from expert.expert import get_state, set_state
from floating_scene import remove_tape
from reference_policy import load
from sim import CUBES, Sim
from training.closed_outcome import proposal, setup
from training.float_teacher import BOUNDS, measure
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_risk import read


def labels(commands, k):
    y = commands.copy()
    # These are training targets only, in the coordinates of archived attention.
    if k == 1:
        y[72:82, 5] = 0.289 + 0.014 * np.arange(10)
    if k == 2:
        y[71:81, 5] = commands[72:82, 5]
        y[81, 5] = y[80, 5]
    if k == 3:
        y[66:71, 4] = commands[65, 4] + (
            commands[71, 4] - commands[65, 4]
        ) * np.linspace(0.25, 1, 5)
    if k == 4:
        y[72:82, 5] = 0.279 + 0.018 * np.arange(10)
        y[82:95, 5] = 0.72
    return y


def cases(env, archive, act, dev=False):
    seed = 75024171 if dev else 49231757
    keys = torch.tensor(np.load("data/closed/attention.npy")[-130:, 0]).long()
    codes = read(act)[2].flatten()
    for i, code in enumerate(np.tile(codes, 2 if dev else 1)):
        code = int(code)
        c = code // 9
        rng = np.random.default_rng([seed, i])
        site = rng.uniform(*BOUNDS)
        face = int(rng.integers(6))
        mask = int(rng.integers(16)) & ~(1 << c)
        idx = int(rng.integers(4))
        true = setup(env, archive, rng, c, site, code, face, mask, idx)
        qpos = env.data.joint(CUBES[c] + "_free").qpos
        qpos[2] += rng.normal(0.0, 0.00055)
        tilt = rng.normal(0, 0.007, 3)
        quat = qpos[3:].copy()
        mujoco.mju_quatIntegrate(quat, tilt, 1)
        qpos[3:] = quat
        mujoco.mj_forward(env.model, env.data)
        err = rng.normal(0.0, 0.65)
        shift = torch.tensor([[true + err]], dtype=torch.float32)
        cmd = proposal(act, code, site, shift, keys)
        yield i, code, c, site, face, mask, true, err, cmd


def test(env, y, site, c, face, mask):
    body = env.data.body(CUBES[c])
    before = None
    for i, cmd in enumerate(np.clip(y, *env.model.actuator_ctrlrange.T)):
        env.step(cmd, render=False, telemetry=False)
        if i == 6:
            before = body.xpos.copy()
    win, stats = measure(env, c, site, face, 0)
    safe = all(measure(env, j, site, 0, 0)[0] for j in range(4) if mask & (1 << j))
    return [
        *stats,
        float(safe),
        float(win and safe),
        *list(1000 * (body.xpos - before)),
    ]


def metrics(values):
    missed = (1 - values[..., -4]).sum(0)
    damage = (1 - values[..., -5]).sum(0)
    distances = np.linalg.norm(values[..., -8:-6], axis=-1)
    p95 = np.quantile(distances, 0.95, axis=0)
    moved = np.linalg.norm(values[..., -3:-1], axis=-1)
    print(
        "miss",
        missed,
        "damage",
        damage,
        "p95",
        p95.round(3),
        "displacement over 3mm",
        (moved > 3).sum(0),
        "passed",
        (missed <= 0.85 * missed[0])
        & (damage <= damage[0])
        & (p95 <= p95[0] + 0.1)
        & (missed[0] > 0),
        flush=True,
    )


@torch.inference_mode()
def run():
    prepare()
    dest = DATA / "u30.npy"
    if dest.exists():
        raise FileExistsError(dest)
    act = load(MODELS / "u14.pt").act
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    records = []
    try:
        with np.load("data/D040.npz") as archive:
            for i, key, c, site, face, mask, true, err, y in cases(env, archive, act):
                if not i:
                    print("sample", y[67:95, 5].round(4), flush=True)
                for cmd in np.clip(y[:65], *env.model.actuator_ctrlrange.T):
                    env.step(cmd, render=False, telemetry=False)
                saved = get_state(env)
                variants = []
                for k in range(5):
                    set_state(env, saved)
                    stats = test(env, labels(y, k)[65:118], site, c, face, mask)
                    variants.append([i, key, *site, mask, face, true, err, k, *stats])
                records.append(variants)
                if (i + 1) % 32 == 0:
                    print("examples", i + 1, flush=True)
                    np.save(dest.with_suffix(".tmp.npy"), records)
    finally:
        env.close()
    assert len(records) == 192
    dest.with_suffix(".tmp.npy").rename(dest)
    metrics(np.asarray(records))


if __name__ == "__main__":
    run()
