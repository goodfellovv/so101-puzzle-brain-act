"""U33 and U50. A single physical pass on the same held objects as U27."""

import numpy as np
import torch

from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.closed_outcome import setup
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_paired_depth import run_trial
from training.unseen_release_views import DEST
from training.unseen_sensed import sample, scenes


@torch.inference_mode()
def run(center=False):
    prepare()
    dest = DATA / ("u50.npy" if center else "u33.npy")
    if dest.exists():
        raise FileExistsError(dest)
    original = np.load(DATA / "depth-rgb.npy")[:, 0]
    scores = (
        original[:, 7] + original[:, 8] if center else np.load(DATA / "u32-depth.npy")
    )
    poses = np.load(DEST / "poses.npy")
    assert len(poses) == len(scores) == len(original) == 384
    act = load(MODELS / "u14.pt").act
    if center:
        act.decoder.factor.load_state_dict(
            torch.load(MODELS / "u49.pt", weights_only=True)
        )
    keys = torch.tensor(np.load("data/closed/attention.npy")[-130:, 0]).long()
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    records = []
    try:
        with np.load("data/D048.npz") as archive:
            for i, code, site, face, mask, idx in scenes(act):
                truth = setup(
                    env, archive, sample(i), code // 9, site, code, face, mask, idx
                )
                np.testing.assert_array_equal(env.data.qpos, poses[i])
                np.testing.assert_array_equal(
                    [i, code, *site, face, mask, idx, truth], original[i, :8]
                )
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
                    float(scores[i]) - truth,
                )
                assert truth == info[0]
                records.append([original[i], [i, code, *site, face, mask, idx, *info]])
                if (i + 1) % 64 == 0:
                    np.save(dest.with_suffix(".tmp.npy"), records)
                    print(i + 1, "pairs", flush=True)
    finally:
        env.close()
    dest.with_suffix(".tmp.npy").rename(dest)
    values = np.asarray(records)
    miss = (1 - values[..., -1]).sum(0)
    damage = (1 - values[..., -2]).sum(0)
    high = np.quantile(np.linalg.norm(values[..., 9:11], axis=-1), 0.95, axis=0)
    for k in range(3):
        part = values[k::3]
        print(k, "miss", (1 - part[..., -1]).sum(0))
    print(
        "errors",
        miss,
        "damage",
        damage,
        "p95",
        high,
        "passed",
        miss[0] > 0
        and miss[1] <= 0.8 * miss[0]
        and damage[1] <= damage[0]
        and high[1] < high[0],
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--center", action="store_true")
    run(**vars(parser.parse_args()))
