"""Fit ACT release query weights offline. No timed signal in the control loop."""

import argparse

import numpy as np
import torch

from evaluate import checksum
from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.kit_data import prepare
from training.unseen_exit import collect, metrics, retract
from training.unseen_grip_data import DATA, MODELS


def fit(data, original):
    ref = data["actions0"]
    queries = ref[:28, 0].astype(int)
    assert len(set(queries)) == len(queries)
    # Isolated training targets for the first unobstructed retraction. The
    # online attention module alone is responsible for emitting these keys.
    assert not np.isin(
        np.load("data/closed/attention.npy", mmap_mode="r")[:, 0], queries
    ).any()
    records = []
    for i in range(len(data["snap"])):
        seq = data[f"actions{i}"]
        if len(seq) >= 28 and np.array_equal(queries, seq[:28, 0]):
            records.append(seq[:28, 6])
    values = np.stack(records)
    print(
        "fit", len(values), "of", len(data["snap"]), "queries", len(queries), flush=True
    )
    yield original
    for gap in (0.49, 0.65, 0.85):
        target = np.interp(np.arange(28), [0, 14, 28], [gap, gap, 0.32])
        gain = (target * values.sum(0)) / np.square(values).sum(0)
        layer = original.clone()
        layer[6 * queries + 5] = (
            original[6 * queries + 5] * torch.tensor(gain, dtype=layer.dtype)[:, None]
        )
        yield layer


def evaluate(env, act, models, src):
    limits = env.model.actuator_ctrlrange[env._actuators].T
    query = act.decoder.queries
    results = []
    for j, matrix in enumerate(models):
        query.weight.copy_(matrix)
        rows = [retract(env, act, limits, snap)[0] for snap in src["snap"]]
        result = np.array(rows)
        if j == 0:
            np.testing.assert_array_equal(result, src["outcome"])
        summary = metrics(result)
        print(
            "model", j, "jam, held, moved, any, incomplete, >100mm", summary, flush=True
        )
        results.append(result)
    query.weight.copy_(models[0])
    return np.stack(results)


def check(chosen, base, dev):
    return bool(
        chosen[1] <= base[1]
        and chosen[2] <= base[2]
        and chosen[4] <= base[4]
        and chosen[3] <= base[3] * (0.85 if dev else 0.75)
        and base[3] > 0
        and (not dev or chosen[5] == 0)
    )


@torch.inference_mode()
def run(dev):
    prepare()
    dest = DATA / ("u176.npy" if dev else "u175.npy")
    best = MODELS / "u175.pt"
    assert not dest.exists() and (dev or not best.exists())
    act = load(MODELS / "u146.pt").act
    original = act.decoder.queries.weight.clone()
    with np.load(DATA / "u174.npz") as train:
        models = list(fit(train, original))
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    try:
        if dev:
            selected = torch.load(best, weights_only=True)
            assert any(torch.equal(selected, m) for m in models[1:])
            models = [original, selected]
            records = np.load("data/closed/attention.npy", mmap_mode="r")
            k = records[:, 0].astype(int)
            assert torch.equal(
                original.view(-1, 6, original.shape[1])[np.unique(k)],
                selected.view(-1, 6, selected.shape[1])[np.unique(k)],
            )
            assert torch.equal(
                original.view(-1, 6, original.shape[1])[:, :5],
                selected.view(-1, 6, selected.shape[1])[:, :5],
            )
            print("same query rows on", len(k), "demonstration steps", flush=True)
            if not (DATA / "u176.npz").exists():
                collect(env, act, 24117782, 128, DATA / "u176.npz")
        with np.load(DATA / ("u176.npz" if dev else "u174.npz")) as src:
            results = evaluate(env, act, models, src)
    finally:
        env.close()
    np.save(dest, results)
    stats = [metrics(m) for m in results]
    eligible = [j for j in range(1, len(models)) if check(stats[j], stats[0], dev)]
    if not dev and eligible:
        j = min(
            eligible,
            key=lambda j: (
                stats[j][3],
                stats[j][1],
                stats[j][4],
                results[j, :, 2].mean(),
            ),
        )
        torch.save(models[j], best)
        print("selected", j, checksum(best))
    print("passed", bool(eligible), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    run(**vars(p.parse_args()))
