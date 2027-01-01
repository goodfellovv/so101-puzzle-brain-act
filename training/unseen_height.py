"""U36. Retarget training demonstrations vertically and test the resulting labels."""

import numpy as np
import torch

from expert.expert import get_state, set_state
from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.float_teacher import Demonstrations
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_release_sweep import cases, test


def teacher(q, millimeters, solver):
    if millimeters == 0:
        return q
    a, b = solver.angles
    u, v = solver.lengths
    # Position changes are applied to demonstrations before fitting any weights.
    t = np.arange(len(q))
    f = np.minimum(np.clip((t - 36) / 33, 0, 1), np.clip((116 - t) / 22, 0, 1))
    delta = (millimeters / 1000) * f**2 * (3 - 2 * f)
    x, y, z = q[:, 1:4].T.astype(np.float64)
    r = u * np.cos(a + x) + v * np.cos(b + x + y)
    h = -u * np.sin(a + x) - v * np.sin(b + x + y) + delta
    bend = np.arccos(np.clip((r * r + h * h - u * u - v * v) / (2 * u * v), -1, 1))
    lift = np.arctan2(-h, r) - np.arctan2(v * np.sin(bend), u + v * np.cos(bend)) - a
    elbow = bend + a - b
    out = q.copy()
    out[:, 1] = lift
    out[:, 2] = elbow
    out[:, 3] = x + y + z - lift - elbow
    np.testing.assert_allclose(out[delta == 0], q[delta == 0], atol=2e-6)
    return out


def evaluate(records, early):
    values = np.asarray(records)
    miss = (1 - values[..., -4]).sum(0)
    damage = (1 - values[..., -5]).sum(0)
    p95 = np.quantile(np.linalg.norm(values[..., -8:-6], axis=-1), 0.95, axis=0)
    good = (
        ((miss < miss[0]) | (p95 < p95[0]))
        if early
        else ((miss <= 0.85 * miss[0]) & (miss[0] > 0) & (p95 <= p95[0]))
    )
    good &= damage <= damage[0]
    print(
        "n",
        len(records),
        "miss",
        miss,
        "damage",
        damage,
        "p95",
        p95.round(3),
        "passed",
        good,
        flush=True,
    )
    return good.any()


@torch.inference_mode()
def run():
    prepare()
    dest = DATA / "u36.npy"
    if dest.exists():
        raise FileExistsError(dest)
    act = load(MODELS / "u14.pt").act
    solver = Demonstrations()
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    records = []
    deviations = (0, -2, -5, -8, 3)
    print("teacher offsets", deviations, flush=True)
    try:
        with np.load("data/D040.npz") as archive:
            for i, key, c, site, face, mask, true, err, y in cases(env, archive, act):
                for cmd in np.clip(y[:36], *env.model.actuator_ctrlrange.T):
                    env.step(cmd, render=False, telemetry=False)
                saved = get_state(env)
                variants = []
                for dz in deviations:
                    set_state(env, saved)
                    labels = teacher(y, dz, solver)
                    for cmd in np.clip(labels[36:65], *env.model.actuator_ctrlrange.T):
                        env.step(cmd, render=False, telemetry=False)
                    stats = test(env, labels[65:118], site, c, face, mask)
                    variants.append([i, key, *site, mask, face, true, err, dz, *stats])
                records.append(variants)
                if (i + 1) % 48 == 0:
                    np.save(dest.with_suffix(".tmp.npy"), records)
                    if len(records) == 48 and not evaluate(records, True):
                        print("no improvement at the first gate", flush=True)
                        break
                    print(i + 1, "sets", flush=True)
    finally:
        env.close()
    dest.with_suffix(".tmp.npy").rename(dest)
    if len(records) == 192:
        evaluate(records, False)


if __name__ == "__main__":
    run()
