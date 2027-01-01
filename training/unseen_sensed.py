"""Offline U27. Compare the same physical placements from two wrist RGB encoders."""

import sys

import numpy as np
import torch

from brain_act.unseen import DepthEncoder
from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.closed_outcome import setup
from training.float_teacher import BOUNDS
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_paired_depth import run_trial
from training.unseen_release_views import DEST, SEED
from training.unseen_risk import read


def scenes(act):
    for i, code in enumerate(np.tile(read(act)[2].flatten(), 2)):
        code = int(code)
        rng = np.random.default_rng([SEED, i])
        site = rng.uniform(*BOUNDS)
        face = int(rng.integers(6))
        mask = int(rng.integers(16)) & ~(1 << (code // 9))
        idx = int(rng.integers(4))
        yield i, code, site, face, mask, idx


def sample(i):
    return np.random.default_rng([SEED, i, 8])


def record(env, archive, act):
    DEST.mkdir(parents=True, exist_ok=False)
    poses = []
    for i, code, site, face, mask, idx in scenes(act):
        setup(env, archive, sample(i), code // 9, site, code, face, mask, idx)
        poses.append(env.data.qpos.copy())
    np.save(DEST / "poses.npy", np.array(poses))
    print("poses", len(poses), flush=True)


def sense(act):
    vision = DepthEncoder().eval()
    vision.load_state_dict(torch.load(MODELS / "u03.pt", weights_only=True))
    values = []
    for start in range(0, 384, 32):
        pairs = np.load(DEST / f"views-{start:03}.npy", mmap_mode="c")
        for pair in pairs:
            initial, raw = torch.from_numpy(pair).permute(0, 3, 1, 2).float() / 255
            grid, color, _ = act.adapt.grid(initial[None], act.adapt.initial())
            rgb = act.adapt.sample(raw[None], grid[:, ::2, ::2], color)
            scores = torch.cat([act.depth(rgb), vision(rgb[:, :, :108, 32:144])], 1)
            values.append(scores.flatten().numpy())
        print(start + len(pairs), "readings", flush=True)
    np.save(DEST / "scores.npy", values)


def compare(env, archive, act):
    dest = DATA / "depth-rgb.npy"
    if dest.exists():
        raise FileExistsError(dest)
    poses = np.load(DEST / "poses.npy")
    scores = np.load(DEST / "scores.npy")
    keys = torch.tensor(np.load("data/closed/attention.npy")[-130:, 0]).long()
    records = []
    for i, code, site, face, mask, idx in scenes(act):
        truth = setup(env, archive, sample(i), code // 9, site, code, face, mask, idx)
        np.testing.assert_array_equal(env.data.qpos, poses[i])
        pair = []
        for value in scores[i]:
            info = run_trial(
                env,
                act,
                archive,
                keys,
                sample(i),
                code,
                site,
                face,
                mask,
                idx,
                float(value) - truth,
            )
            assert truth == info[0]
            pair.append([i, code, *site, face, mask, idx, *info])
        records.append(pair)
        if (i + 1) % 64 == 0:
            np.save(dest.with_suffix(".tmp.npy"), records)
            print(i + 1, "pairs", flush=True)
    dest.with_suffix(".tmp.npy").rename(dest)
    vals = np.asarray(records)
    miss = (1 - vals[:, :, -1]).sum(0)
    damage = (1 - vals[:, :, -2]).sum(0)
    precision = np.quantile(np.abs(vals[:, :, 8]), 0.95, axis=0)
    high = np.quantile(np.linalg.norm(vals[:, :, 9:11], axis=-1), 0.95, axis=0)
    for k in range(3):
        print(k, "errors", (1 - vals[k::3, :, -1]).sum(0))
    print(
        "errors",
        miss,
        "damage",
        damage,
        "sensor p95",
        precision,
        "release p95",
        high,
        "passed",
        miss[0] > 0
        and miss[1] <= 0.8 * miss[0]
        and damage[1] <= damage[0]
        and precision[1] < precision[0],
        flush=True,
    )


@torch.inference_mode()
def run():
    prepare()
    act = load(MODELS / "u14.pt").act
    if sys.argv[1] == "sense":
        sense(act)
        return
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    try:
        with np.load("data/D048.npz") as archive:
            op = {"record": record, "compare": compare}[sys.argv[1]]
            op(env, archive, act)
    finally:
        env.close()


if __name__ == "__main__":
    run()
