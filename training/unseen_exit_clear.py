"""U177/U178. Distil clearance demonstrations into the existing ACT projection."""

import argparse

import mujoco
import numpy as np
import torch

from evaluate import checksum
from expert.expert import set_state
from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.kit_data import prepare
from training.unseen_exit import collect, metrics, retract
from training.unseen_grip_data import DATA, MODELS


def lift(env, snap, height):
    # Demonstration maker only. Preserve pitch while backing out along gravity.
    set_state(env, snap)
    jac = np.empty((3, env.model.nv))
    site = env.model.site("gripperframe").id
    current = env.data.qpos[:6].copy()
    anchor = env.data.site("gripperframe").xpos.copy()
    upper, lower = env.model.actuator_ctrlrange[env._actuators].T[::-1]
    for j in range(8):
        goal = anchor + [0.0, 0.0, height * (j + 1) / 8]
        error = goal - env.data.site("gripperframe").xpos
        mujoco.mj_jacSite(env.model, env.data, jac, None, site)
        basis = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
        mat = jac[:, 1:4] @ basis
        delta = np.linalg.solve(mat.T @ mat + np.eye(2) * 0.000064, mat.T @ error)
        current[1:4] += basis @ delta
        current = np.clip(current, lower, upper)
        env.data.qpos[:6] = current
        mujoco.mj_forward(env.model, env.data)
    return current


def smooth(z):
    x = np.clip(z, 0, 1)
    return x * x * (3 - 2 * x)


def demonstrations(env, data, height, opening):
    goals = []
    starts = []
    for i, snap in enumerate(data["snap"]):
        high = lift(env, snap, height)
        set_state(env, snap)
        q = env.data.qpos[:6].copy()
        starts.append(q)
        home = data[f"actions{i}"][-1, 1:]
        t = np.arange(1, 40)
        up = smooth(t / 8)
        back = smooth((t - 8) / 32)
        y = q + np.outer(up, high - q) + np.outer(back, home - high)
        y[:, 5] = np.interp(t, [1, 16, 30], [opening, opening, home[5]])
        goals.append(y)
    return np.stack(starts), np.stack(goals)


def candidates(env, act, src):
    ref = act.decoder.queries.weight.clone()
    yield ref
    query = src["actions0"][:39, 0].astype(int)
    assert len(set(query)) == 39
    other = np.load("data/closed/attention.npy", mmap_mode="r")[:, 0].astype(int)
    assert not np.isin(query, other).any()
    assert all(
        np.array_equal(query, src[f"actions{i}"][:39, 0])
        for i in range(len(src["snap"]))
    )
    ids = (6 * query[:, None] + np.arange(6)).flatten()
    factor = act.decoder.factor.weight[:, -8:-1].numpy().astype(float)
    restore = np.linalg.pinv(factor, rcond=1e-5)
    for height in (0.028, 0.045):
        for gap in (0.49, 0.70):
            q, y = demonstrations(env, src, height, gap)
            design = np.column_stack([np.ones(len(q)), q])
            original = ref[ids].numpy().astype(float)
            # Fit to demonstrations, with extra ridge penalty on dependence
            # on the initial jaw gap. Its range is narrow in contact examples.
            regularizer = np.diag([1e-4, 0.001, 0.005, 0.005, 0.005, 0.001, 1.0])
            target = y.reshape(len(q), -1)
            prev = design @ factor.T @ original.T
            delta = np.linalg.solve(
                design.T @ design + regularizer, design.T @ (target - prev)
            )
            out = ref.clone()
            out[ids] = torch.tensor(original + (restore.T @ delta).T, dtype=out.dtype)
            after = design @ factor.T @ out[ids].numpy().T
            print(
                "fit",
                height,
                gap,
                "p95 rad",
                round(float(np.quantile(np.abs(after - target), 0.95)), 5),
                flush=True,
            )
            assert torch.equal(
                out.view(-1, 6, out.size(1))[np.unique(other)],
                ref.view(-1, 6, out.size(1))[np.unique(other)],
            )
            yield out


def evaluate(env, act, models, src):
    limits = env.model.actuator_ctrlrange[env._actuators].T
    query = act.decoder.queries
    results = []
    for j, matrix in enumerate(models):
        query.weight.copy_(matrix)
        rows = []
        for i, snap in enumerate(src["snap"]):
            observed, _ = retract(env, act, limits, snap)
            deviation = np.abs(src[f"actions{i}"][-1, 1:] - env.data.qpos[:6]).max()
            rows.append(np.r_[observed, deviation])
        result = np.array(rows)
        if j == 0:
            np.testing.assert_array_equal(result[:, :5], src["outcome"])
        summary = metrics(result[:, :5])
        print(
            "model",
            j,
            "jam, held, moved, any, incomplete, >100mm",
            summary,
            "worst return rad",
            round(result[:, 5].max(), 5),
            flush=True,
        )
        results.append(result)
    query.weight.copy_(models[0])
    return np.stack(results)


def completed(rows):
    return (rows[:, 3] > 0) & (rows[:, 5] <= 0.06)


@torch.inference_mode()
def run(dev):
    prepare()
    dest = DATA / ("u178.npy" if dev else "u177.npy")
    best = MODELS / "u177.pt"
    assert not dest.exists() and (dev or not best.exists())
    act = load(MODELS / "u146.pt").act
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    try:
        if dev:
            selected = torch.load(best, weights_only=True)
            original = act.decoder.queries.weight.clone()
            models = [original, selected]
            records = np.load("data/closed/attention.npy", mmap_mode="r")
            k = np.unique(records[:, 0].astype(int))
            assert torch.equal(
                original.view(-1, 6, original.shape[1])[k],
                selected.view(-1, 6, selected.shape[1])[k],
            )
            if not (DATA / "u178.npz").exists():
                collect(env, act, 64434024, 128, DATA / "u178.npz")
        else:
            with np.load(DATA / "u174.npz") as train:
                models = list(candidates(env, act, train))
        with np.load(DATA / ("u178.npz" if dev else "u174.npz")) as src:
            results = evaluate(env, act, models, src)
    finally:
        env.close()
    np.save(dest, results)
    stats = [metrics(m[:, :5]) for m in results]
    if dev:
        a, b = stats
        ok = (
            b[1] <= a[1]
            and not b[5]
            and b[2] <= 0.75 * a[2]
            and a[2] > 0
            and np.all(completed(results[1])[completed(results[0])])
        )
    else:
        eligible = [
            j
            for j in range(1, len(models))
            if not stats[j][1] and stats[j][2] <= 14 and completed(results[j]).all()
        ]
        if eligible:
            j = min(eligible, key=lambda j: (stats[j][2], results[j, :, 2].mean()))
            torch.save(models[j], best)
            print("selected", j, checksum(best))
        ok = len(eligible) > 0
    print("passed", bool(ok), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    run(**vars(p.parse_args()))
