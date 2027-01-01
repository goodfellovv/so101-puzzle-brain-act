"""Offline sensitivity study with paired observed sensor noise by last regrasp."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.unseen import DepthEncoder
from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.closed_outcome import proposal, setup
from training.float_teacher import BOUNDS, measure
from training.kit_data import prepare
from training.unseen_cohorts import grouped
from training.unseen_grip_data import DATA, MODELS
from training.unseen_risk import read


def noise(act):
    vision = DepthEncoder().eval()
    vision.load_state_dict(torch.load(MODELS / "u03.pt", weights_only=True))
    values = []
    for rgb, truth, k, _ in grouped("dev"):
        gray = F.avg_pool2d(rgb[:, :, :96, 8:88].mean(1, True), 4)
        old = act.contact.shift((gray - 0.4).flatten(1)).flatten()
        new = vision(rgb).flatten()
        values.append(torch.stack([k, old - truth, new - truth], 1))
    all_rows = torch.cat(values).numpy()
    return [all_rows[all_rows[:, 0] == v, 1:] for v in [-1, 0, 1]]


def run_trial(env, m, archive, keys, rng, code, site, face, mask, idx, err):
    cell = code // 9
    truth = setup(env, archive, rng, cell, site, code, face, mask, idx)
    shift = torch.tensor([[truth + err]], dtype=torch.float32)
    commands = proposal(m, code, site, shift, keys)
    for cmd in np.clip(commands, *env.model.actuator_ctrlrange.T):
        env.step(cmd, render=False, telemetry=False)
    for _ in range(12):
        env.advance(telemetry=False)
    hit, delta = measure(env, cell, site, face, 0)
    safe = all(measure(env, j, site, 0, 0)[0] for j in range(4) if mask & (1 << j))
    return [truth, err, *delta, hit, safe, hit and safe]


@torch.inference_mode()
def run():
    seed = 78726113
    prepare()
    dest = DATA / "depth-pairs.npy"
    if dest.exists():
        raise FileExistsError(dest)
    act = load(MODELS / "u14.pt").act
    errors = noise(act)
    codes = np.tile(read(act)[2].flatten(), 2)
    keys = torch.tensor(np.load("data/closed/attention.npy")[-130:, 0]).long()
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    records = []
    try:
        with np.load("data/D048.npz") as archive:
            for i, code in enumerate(codes):
                code = int(code)
                rng = np.random.default_rng([seed, i])
                cell = code // 9
                group = errors[code // 3 % 3]
                residuals = group[int(rng.integers(len(group)))]
                site = rng.uniform(*BOUNDS)
                face = int(rng.integers(6))
                mask = int(rng.integers(16)) & ~(1 << cell)
                idx = int(rng.integers(4))
                outcomes = []
                for err in residuals:
                    info = run_trial(
                        env,
                        act,
                        archive,
                        keys,
                        np.random.default_rng([seed, i, 8]),
                        code,
                        site,
                        face,
                        mask,
                        idx,
                        err,
                    )
                    outcomes.append([i, code, *site, face, mask, idx, *info])
                assert outcomes[0][7] == outcomes[1][7]
                records.append(outcomes)
                if (i + 1) % 64 == 0:
                    np.save(dest.with_suffix(".tmp.npy"), records)
                    print(i + 1, "pairs", flush=True)
    finally:
        env.close()
    dest.with_suffix(".tmp.npy").rename(dest)
    values = np.asarray(records)
    miss = (1 - values[:, :, -1]).sum(0)
    damage = (1 - values[:, :, -2]).sum(0)
    high = np.quantile(np.linalg.norm(values[:, :, 9:11], axis=-1), 0.95, axis=0)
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
    run()
