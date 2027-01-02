"""U245/U246. Supervise a chunk projection before training the wrist selection.

This is an isolated actuator benchmark with teacher labels, not a live policy.
"""

import argparse
import json
from functools import partial

import numpy as np

from training.unseen_carry_contacts import Replay
from training.unseen_inclined import CFG, DATA, demonstration
from training.unseen_two_sides import example, rollout, stats

WEIGHTS = DATA / "u245-output.npz"


def demos(env, corner, seed, count):
    params = json.loads(CFG.read_text())
    rows, actions = [], []
    for i in range(count):
        c, site, *_ = example(seed, 4 * i + corner)
        env.reset("scatter_0")
        y = demonstration(env, site, c, params=params)
        if y is not None:
            rows.append(site)
            actions.append(y)
    return np.array(rows), np.array(actions, dtype=np.float32)


def hidden(x, w, b):
    return np.tanh(x @ w + b)


def solve(x, target):
    x = x.astype(np.float64)
    t = target.reshape(len(target), -1)
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 1.0e-7, x.T @ t).astype(
        np.float32
    )


def train(env):
    assert not WEIGHTS.exists()
    rng = np.random.default_rng(550683)
    w = rng.normal(0, 0.63, (2, 96))
    b = rng.normal(0, 0.75, 96)
    heads = []
    passed = True
    for c in range(4):
        x, y = demos(env, c, 6178043, 512)
        mean = x.mean(0)
        if not c:
            w = (w / x.std(0)[:, None]).astype(np.float32)
            b = (b - mean @ w).astype(np.float32)
        h = hidden(x.astype(np.float32), w, b)
        head = solve(h, y)
        np.savez(DATA / f"u245-train-{c}.npz", x=x, y=y)
        heads.append(head)
        print(
            c,
            "examples",
            len(x),
            "chunk",
            y.shape[1:],
            "projection max",
            np.abs(head).max(),
            flush=True,
        )
        tx, ty = demos(env, c, 5976441, 128)
        pred = (hidden(tx.astype(np.float32), w, b) @ head).reshape(ty.shape)
        errors = np.abs(pred - ty).max((1, 2))
        tail = np.quantile(errors, [0.5, 0.9, 0.95, 1])
        print(c, "reachable", len(tx), "max error p50/90/95/100", tail, flush=True)
        passed &= bool(len(tx) >= 0.95 * 128 and tail[2] <= 0.004)
        del x, y, h, tx, ty, pred
    if passed:
        np.savez(WEIGHTS, w=w, b=b, heads=np.stack(heads))
    print("passed", passed, flush=True)


def validate(env):
    with np.load(WEIGHTS) as weights:
        w, b, heads = weights["w"], weights["b"], weights["heads"]

    def predict(_, site, c):
        return (hidden(site.astype(np.float32), w, b) @ heads[c]).reshape(-1, 6)

    teacher = partial(demonstration, params=json.loads(CFG.read_text()))
    records = []
    for i in range(128):
        case = example(3217689, i)
        records.append([rollout(env, case, f) for f in (teacher, predict)])
        if (i + 1) % 16 == 0:
            print("pairs", i + 1, np.array(records)[:, :, 2].sum(0), flush=True)
    values = np.asarray(records)
    np.save(DATA / "u246.npy", values)
    for k in range(2):
        stats(values[:, k])
    old, new = values[:, :, 2].sum(0)
    ok = (
        new >= max(old - 4, 105)
        and values[:, 1, 3].sum() <= 1
        and not values[:, 1, 4].sum()
    )
    print("passed", bool(ok), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    env = Replay()
    try:
        (validate if p.parse_args().test else train)(env)
    finally:
        env.close()
