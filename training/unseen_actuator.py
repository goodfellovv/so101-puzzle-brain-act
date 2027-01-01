"""Simulate the proposal alternatives in isolation and read back forces offline."""

import numpy as np
import torch

from expert.expert import get_state, set_state
from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.closed_outcome import proposal
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.unseen_pressure import uniform, variations


@torch.inference_mode()
def run():
    prepare()
    act = load(MODELS / "u146.pt").act
    layer = act.decoder.queries
    keys = torch.tensor(np.load("data/closed/attention.npy")[-130:, 0]).long()
    models = list(variations(keys, layer))
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    records = []
    try:
        index = env._actuators[-1]
        lower = env.model.actuator_forcerange[index, 0]
        with np.load("data/D040.npz") as archive:
            for i, code, c, site, face, mask, truth, err, base, shift in uniform(
                env, archive, act, keys
            ):
                for cmd in np.clip(base[:66], *env.model.actuator_ctrlrange.T):
                    env.step(cmd, render=False, telemetry=False)
                snap = get_state(env)
                rows = []
                for weight in models:
                    layer.weight.copy_(weight)
                    y = proposal(act, code, site, shift, keys)
                    set_state(env, snap)
                    steps = []
                    for cmd in np.clip(y[66:73], *env.model.actuator_ctrlrange.T):
                        env.step(cmd, render=False, telemetry=False)
                        steps.append(
                            np.r_[
                                env.data.ctrl[index],
                                env.data.actuator_force[index],
                                env.data.qpos,
                            ]
                        )
                    rows.append(steps)
                layer.weight.copy_(models[0])
                records.append(rows)
                if i == 23:
                    break
    finally:
        env.close()
    a = np.asarray(records)
    assert a.shape[:3] == (24, 5, 7)
    delta = np.abs(a[:, 1:] - a[:, :1])
    movement = delta[:, :, :6, 0].max(axis=2)
    torque = delta[:, :, :6, 1].max(axis=2)
    state = delta[:, :, :6, 2:].max(axis=(2, 3))
    compressed = a[:, :, :6, 1]
    opened = a[:, :, 6, 1]
    print(
        "minimum command change",
        movement.min(0),
        "max torque change",
        torque.max(0),
        "max qpos change",
        state.max(0),
    )
    print(
        "pre-release limits",
        lower,
        "torque",
        compressed.min(),
        compressed.max(),
        "jaw",
        a[:, :, :6, 7].min(),
        a[:, :, :6, 7].max(),
    )
    print(
        "first opening",
        a[:, :, 6, 0].min(),
        a[:, :, 6, 0].max(),
        "torque",
        opened.min(),
        opened.max(),
    )
    passed = (
        (movement > 0.15).all()
        and (torque == 0).all()
        and (state == 0).all()
        and (compressed == lower).all()
    )
    print("saturation verified", bool(passed))


if __name__ == "__main__":
    run()
