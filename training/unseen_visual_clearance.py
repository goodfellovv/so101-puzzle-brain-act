"""U216–217. Preserve correlated wrist errors when testing a decoder in isolation."""

import argparse

import numpy as np
import torch

from evaluate import checksum
from floating_scene import remove_tape
from sim import Sim
from training.kit_data import prepare
from training.unseen_approach import (
    RECORD,
    check,
    keys,
    latent,
    load_base,
    project,
    solve,
    tool_pose,
)
from training.unseen_approach_check import trial
from training.unseen_coherence import DEV, layout
from training.unseen_coherence_fit import load
from training.unseen_focus import groups
from training.unseen_grip_data import DATA, MODELS
from training.unseen_miss_time import tracking
from training.unseen_texture import read

MODEL = MODELS / "u216.pt"


def split_sets():
    for k in ("dev", "trio-dev", "procedural", "neighbors"):
        yield k, groups(k)
    yield "u80", load(DEV)[:-1]


def observations(act, dataset, seed):
    z, q, a, t = dataset
    v = act.attention
    from training.neural_priority import SITES

    zero = torch.tensor([0.02, -0.16])
    torch.testing.assert_close(v.positions * 0.002 + zero, SITES, atol=2e-6, rtol=0.0)
    out = act.focus.branches(z, q, a)
    xy = q[:, :2] * 0.002 + zero
    truth = (xy + 0.004 * t[:, :2]).numpy()
    yaw = (torch.atan2(t[:, 3], t[:, 2]) * 0.25).numpy()
    obs = (xy + 0.004 * out[:, :2]).numpy()
    predicted = (torch.atan2(out[:, 3], out[:, 2]) * 0.25).numpy()
    allowed = np.linalg.norm(truth - obs, axis=1) <= 0.010
    ind = np.flatnonzero(allowed)
    labels = np.column_stack([truth[ind], yaw[ind]])
    x = torch.cat(
        [
            latent(act, obs[i], predicted[i], seed + j)[0]
            for j, i in enumerate(np.array_split(ind, (len(ind) + 95) // 96))
        ]
    )
    return x, labels, ind


def margins(env, points, cmd):
    tip = tool_pose(env, cmd)
    axis = tip[:, 3:]
    angle = points[:, 2] - np.arctan2(axis[:, 1], axis[:, 0])
    corner = 20 * (np.abs(np.cos(angle)) + np.abs(np.sin(angle)) - 1)
    lateral = ((points[:, :2] - tip[:, :2]) * axis).sum(1) * 1000
    return np.stack([-lateral + corner, lateral + corner], 1)


@torch.inference_mode()
def benchmark():
    assert not MODEL.exists()
    env = tracking()
    act = load_base()
    batch = read(DATA / "u214.pt")
    orig = act.decoder.queries.weight
    trained = solve(orig, batch)
    check(orig, trained, keys())
    recordings = []
    for j, (name, obs) in enumerate(split_sets()):
        x, y, idx = observations(act, obs, 729684 + j * 1000)
        if name == "u80":
            scene = layout(DEV[0], 0)
            np.testing.assert_allclose(y[:4, :2], scene[:, :2], atol=0.000002)
            np.testing.assert_allclose(
                np.cos((y[:4, 2] - scene[:, 3]) * 4), 1, atol=2e-6
            )
        commands = [project(x, m, keys()[[20, 23]]) for m in (orig, trained)]
        raw = np.array(
            [[margins(env, y, seq[:, t]) for t in (0, 1)] for seq in commands]
        )
        records = raw.transpose(2, 0, 1, 3)
        print(
            name,
            len(y),
            "excluded",
            len(obs[0]) - len(idx),
            "counterpart fixed",
            (records[:, :, :, 0] > 2).sum(0).tolist(),
            flush=True,
        )
        if name == "u80":
            np.savez(
                DATA / "u216-physical.npz", x=x.numpy(), y=y, idx=idx, records=records
            )
        recordings.append(records)
    values = np.concatenate(recordings)
    np.save(DATA / "u216.npy", values)
    a = (values[:, :, :, 0] > 2).sum(0)
    b = (values[:, :, :, 1] > 8).sum(0)
    print(
        "counts",
        len(values),
        "over fixed",
        a.tolist(),
        "over moving",
        b.tolist(),
        flush=True,
    )
    ok = bool(
        (a[0] >= 20).all()
        and (a[1] <= a[0] * 0.6).all()
        and (b[1] <= b[0] + len(values) * 0.01).all()
    )
    if ok:
        torch.save(trained, MODEL)
        print("saved", checksum(MODEL))
    print("passed", ok, flush=True)


def indices(measurements):
    order = np.random.default_rng(982641).permutation(len(measurements))
    risk = measurements[order, 0, :, 0].max(axis=1) > 1
    ordinary = order[~risk][:48]
    skipped = order[~risk][48:]
    difficult = order[risk][:48]
    selected = np.r_[ordinary, difficult, skipped][:96]
    assert len(set(selected)) == 96 and len(ordinary) == 48
    return selected, len(difficult)


@torch.inference_mode()
def physical():
    path = DATA / "u217.npz"
    assert not path.exists()
    # Read only our own cached training-time arrays. No test rollout is used.
    with np.load(DATA / "u216-physical.npz") as cached:
        x = torch.from_numpy(cached["x"])
        y, index, measures = cached["y"], cached["idx"], cached["records"]
    ids, n = indices(measures)
    act = load_base()
    prior, variant = act.decoder.queries.weight, read(MODEL)
    check(prior, variant, keys())
    print("stress examples", n, "ordinary", len(ids) - n, flush=True)
    chunks = [(x[ids] @ m.T).reshape(len(ids), -1, 6) for m in (prior, variant)]
    start = np.load(RECORD, mmap_mode="r")[752, 7:13]
    env = Sim(render=False, light_render=True)
    records = []
    try:
        remove_tape(env)
        limits = env.model.actuator_ctrlrange[env._actuators].T
        for i, k in enumerate(ids):
            pose = y[k, :2], y[k, 2], i % 6
            records.append(
                [trial(env, act, limits, ch[i], pose, start) for ch in chunks]
            )
            if (i + 1) % 12 == 0:
                print(i + 1, np.array(records)[:, :, 0].sum(0), flush=True)
    finally:
        env.close()
    values = np.array(records)
    np.savez(path, indices=index[ids], measures=measures[ids], outcome=values, n=n)
    won = values[:, :, 0].astype(bool)
    nominal = np.ones(len(won), dtype=bool)
    nominal[48 : 48 + n] = False
    common = won.all(1)
    tail = np.quantile(np.abs(values[common, :, 4]), 0.95, axis=0)
    gain = np.diff(won.sum(0))[0]
    for name, g in [
        ("all", np.ones(len(won), bool)),
        ("nominal", nominal),
        ("stress", ~nominal),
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
    ok = (
        gain >= 3 and np.diff(won[nominal].sum(0))[0] >= -1 and tail[1] <= tail[0] + 0.7
    )
    print("passed", bool(ok), flush=True)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--physical", action="store_true")
    if p.parse_args().physical:
        physical()
    else:
        benchmark()
