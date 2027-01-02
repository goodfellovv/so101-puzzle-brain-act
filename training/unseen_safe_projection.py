"""U249–250. Select a joint projection on physical returns in the training domain."""

import argparse

import numpy as np

from training.unseen_carry_contacts import Replay
from training.unseen_short_decoder import DATA, WEIGHTS, hidden, solve
from training.unseen_two_sides import example, rollout, stats

MODEL = DATA / "u249-output.npz"


def projection(w, b, heads, shift):
    if not shift:
        return heads
    result = heads.copy()
    for c in (1, 3):
        with np.load(DATA / f"u245-train-{c}.npz") as f:
            x, y = f["x"], f["y"]
        x[:, 0] -= shift / 1000
        result[c] = solve(hidden(x.astype(np.float32), w, b), y)
    return result


def compare(env, w, b, heads, cases):
    def predict(_, site, c):
        return (hidden(site.astype(np.float32), w, b) @ heads[c]).reshape(-1, 6)

    return np.array([rollout(env, case, predict) for case in cases])


def train(env):
    assert not MODEL.exists()
    with np.load(WEIGHTS) as a:
        w, b, heads = a["w"], a["b"], a["heads"]
    cases = [example(6528174, 2 * i + 1) for i in range(40)]
    values = []
    choices = [0, 0.35, 0.65, 0.95]
    ratings = []
    for shift in choices:
        policy = projection(w, b, heads, shift)
        v = compare(env, w, b, policy, cases)
        values.append(v)
        won, hit, early = v[:, 2:5].sum(0).astype(int).tolist()
        tail = np.quantile(np.linalg.norm(v[:, 6:8], axis=1), 0.95)
        ratings.append((int(early), int(hit), -int(won), tail))
        print(
            "training",
            shift,
            "correct",
            won,
            "damage",
            hit,
            "early",
            early,
            "p95",
            tail,
            flush=True,
        )
        del policy
    np.save(DATA / "u249.npy", values)
    k = min(range(len(choices)), key=lambda i: ratings[i])
    early, hit, loss, _ = ratings[k]
    passed = not early and not hit and -loss >= 32 and ratings[k][:3] < ratings[0][:3]
    if passed:
        policy = projection(w, b, heads, choices[k])
        np.savez(MODEL, w=w, b=b, heads=policy)
    print("choice", choices[k], "passed", passed, flush=True)


def validate(env):
    with np.load(MODEL) as a:
        w, b, heads = a["w"], a["b"], a["heads"]
    blocks = []
    for j in range(8):
        cases = [example(7810425, 24 * j + i) for i in range(24)]
        blocks.append(compare(env, w, b, heads, cases))
        print("checked", len(blocks) * 24, np.vstack(blocks)[:, 2:5].sum(0), flush=True)
    values = stats(np.vstack(blocks))
    np.save(DATA / "u250.npy", values)
    won, hit, early = values[:, 2:5].sum(0).astype(int).tolist()
    print("passed", won >= 164 and hit <= 1 and not early, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    env = Replay()
    try:
        (validate if p.parse_args().test else train)(env)
    finally:
        env.close()
