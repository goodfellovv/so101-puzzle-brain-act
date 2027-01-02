"""U242–U243. Optimize contact demonstrations off-policy. No runtime imports."""

import argparse
import json
from functools import partial

import numpy as np

from expert.kinematics import OPEN, solve_ik
from training.unseen_carry_contacts import Replay
from training.unseen_finger import alternate
from training.unseen_press import OFFSETS, scenario, test
from training.unseen_two_sides import DATA, END, START, blend, example, rollout, stats

CFG = DATA / "u242.json"


def edge(env, site, c, axis, *, params):
    if axis != 0 or c % 2 == 0 or params is None:
        return alternate(env, site, c, axis)
    pitch, z, r = params
    touch = site + OFFSETS[c] + [r / 1000, 0]
    start = touch + [0.009, 0]
    q = env.data.qpos[:6].copy()
    output = []
    for p, h, n in [
        (start, 0.051, 1),
        (start, z / 1000, 13),
        (touch, z / 1000, 18),
        (touch, z / 1000, 3),
        (start, z / 1000, 14),
        (start, 0.051, 12),
    ]:
        x = solve_ik(
            env.model, env.data, np.r_[p, h], 0, OPEN, q, pitch=np.pi / 2 - pitch
        )
        if x is None:
            return None
        output.append(blend(q, x, n))
        q = x
    return np.vstack(output)


def demonstration(env, site, c, *, params):
    a = alternate(env, site, c, 1)
    b = edge(env, site, c, 0, params=params)
    if a is None or b is None:
        return None
    return np.vstack(
        [
            blend(START, a[0], 52),
            a,
            blend(a[-1], b[0], 48),
            b,
            blend(b[-1], END, 70),
            np.tile(END, (8, 1)),
        ]
    )


def train(env):
    assert not CFG.exists()
    params = [None] + [(0.14, z, r) for z in [18, 24, 30] for r in [48, 50, 52, 54, 56]]
    states = [scenario(11803761, 8 * (i // 2) + 1 + 2 * (i % 2)) for i in range(20)]
    scores = []
    all_cases = []
    for p in params:
        obs = np.array([test(env, case, partial(edge, params=p)) for case in states])
        reached, hits, harm = obs[:, 2:5].sum(0).astype(int).tolist()
        mean = float(np.nan_to_num(abs(obs[:, 5]), nan=10).mean())
        scores.append((int(harm == 0), hits, reached, -mean))
        all_cases.append(obs)
        print(
            p,
            "reached",
            reached,
            "hits",
            hits,
            "damaged",
            harm,
            "mae",
            round(mean, 3),
            flush=True,
        )
    np.save(DATA / "u242.npy", all_cases)
    selected = max(range(len(params)), key=lambda i: scores[i])
    safe, won, _, _ = scores[selected]
    ok = bool(safe and won >= 18 and won >= scores[0][1] + 2)
    if ok:
        CFG.write_text(json.dumps(params[selected]) + "\n")
    print("choice", params[selected], "passed", ok, flush=True)


def validate(env):
    params = json.loads(CFG.read_text())
    out = DATA / "u243.npy"
    assert not out.exists()
    fit = partial(demonstration, params=params)
    records = []
    for i in range(128):
        records.append(rollout(env, example(7861456, i), fit))
        if (i + 1) % 32 == 0:
            print(i + 1, int(np.array(records)[:, 2].sum()), flush=True)
    values = stats(records)
    np.save(out, values)
    ok = (
        values[:, 2].sum() >= 109 and values[:, 3].sum() <= 1 and not values[:, 4].sum()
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
