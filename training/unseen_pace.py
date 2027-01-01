"""Offline screening of shorter demonstration labels. No connection to runtime."""

import numpy as np
import torch

from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.auto_reference import angles
from training.float_teacher import populate
from training.kit_data import prepare
from training.rollin import diagnostics
from training.train_brain import TRANSFORMS
from training.unseen_grip_data import DATA, MODELS


def demonstrations():
    log = np.load("data/closed/attention.npy")
    split = np.where((log[:-1, 13:] != log[1:, 7:13]).any(1))[0] + 1
    clips = np.split(log, split)[10:18]
    keep = []
    for group in clips:
        key = group[:, 0].astype(int)
        first = np.r_[0, np.where(np.diff(key))[0] + 1]
        tokens = key[first]
        assert len(np.unique(tokens)) == len(tokens) == 240
        if not keep:
            order = tokens.copy()
        np.testing.assert_array_equal(order, tokens)
        keep.append(np.diff(np.r_[first, len(key)]) > 1)
    pause = np.maximum.reduce(keep)
    pause[[0, -1]] = True
    candidates = np.where(~pause)[0]
    compressed = np.delete(order, candidates[2::5])
    return torch.tensor(order), torch.tensor(compressed)


def execute(env, model, observation, turn, labels):
    (index, g, h), state = observation
    cell = index % 4
    populate(env, state, cell, np.array([0.205, 0.06]))
    _, _, before, held = diagnostics(env, cell)
    assert held
    prev = int((g if h == 9 else h) + 1)
    one = torch.eye(10)
    zero = torch.zeros(1, 3)
    q = angles(env)
    z = model.condition(
        one[[2 + turn]],
        one[[2 + prev]],
        q,
        zero,
        zero,
        zero[:, :1],
        zero[:, :2],
        torch.eye(4)[[cell]],
    )
    actions = model.decoder.queries(z).view(-1, 6)[labels]
    context = model.servo.values.weight[:, labels].T
    # Training labels and ideal evidence of a grasp. Joint feedback remains live.
    lower, upper = env.model.actuator_ctrlrange[env._actuators].T
    next_index = {
        int(t): int(labels[min(i + 1, len(labels) - 1)]) for i, t in enumerate(labels)
    }
    loc = {int(t): i for i, t in enumerate(labels)}
    key = int(labels[0])
    for step in range(390):
        j = loc[key]
        target = actions[j : j + 1]
        env.step(
            np.clip(target[0].numpy().astype(float), lower, upper),
            render=False,
            telemetry=False,
        )
        old, q = q, angles(env)
        y, refresh, _ = model.servo(context[j : j + 1], target, old, q)
        if refresh.item():
            break
        if model.servo.score(y).argmax().item() != key:
            key = next_index[key]
    d, _, after, held = diagnostics(env, cell)
    success = bool(
        refresh.item() and held and np.array_equal(after, TRANSFORMS[turn] @ before)
    )
    return [int(success), step + 1, abs(d[1])]


@torch.inference_mode()
def run():
    prepare()
    dest = DATA / "u52.npy"
    if dest.exists():
        raise FileExistsError(dest)
    original, shorter = demonstrations()
    print("different tokens", len(original), len(shorter), flush=True)
    act = load(MODELS / "u22.pt").act
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    rng = np.random.default_rng(576022)
    rows = []
    try:
        with np.load("data/D040.npz") as archive:
            indices = rng.permutation(np.flatnonzero(archive["meta"][:, 1] != 9))[:16]
            print("indices", indices, flush=True)
            for i in indices:
                inputs = (archive["meta"][i], archive["states"][i])
                for turn in range(3):
                    a, b = [
                        execute(env, act, inputs, turn, k) for k in (original, shorter)
                    ]
                    rows.append([a, b])
                    np.save(dest, rows)
                    if len(rows) % 6 == 0:
                        print(len(rows), "pairs", np.mean(rows, 0).round(3), flush=True)
                    if not a[0] or not b[0]:
                        print(
                            "first failure", i, turn, a, b, "passed False", flush=True
                        )
                        return
    finally:
        env.close()
    records = np.asarray(rows)
    time = records[..., 1].mean(0)
    offset = np.quantile(records[..., 2], 0.95, 0)
    print(
        "duration",
        time,
        "offset p95",
        offset,
        "passed",
        time[1] <= 0.90 * time[0] and offset[1] <= offset[0] + 0.15,
        flush=True,
    )


if __name__ == "__main__":
    run()
