"""Offline sampling for the four-cell ACT policy. Never imported for control."""

import numpy as np
import torch

from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.closed_outcome import proposal, setup
from training.float_teacher import BOUNDS, measure
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS

CODES = (2, 3, 5, 8, 14, 16, 17, 18, 21, 24, 31, 34)


@torch.inference_mode()
def run(dev=False):
    seed = 772354 if dev else 534856
    prepare()
    dest = DATA / ("scatter-dev.npy" if dev else "scatter.npy")
    if dest.exists():
        raise FileExistsError(dest)
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    m = load(MODELS / "u14.pt").act
    keys = torch.tensor(np.load("data/closed/attention.npy")[-130:, 0]).long()
    rows = []
    try:
        with np.load("data/D048.npz" if dev else "data/D040.npz") as archive:
            for i in range(48 * len(CODES)):
                rng = np.random.default_rng([seed, i])
                idx, k = divmod(i, len(CODES))
                code = CODES[k]
                cell = code // 9
                site = rng.uniform(*BOUNDS)
                face = int(rng.integers(6))
                noise = rng.normal(0, 0.65)
                mask = idx % 8 % (1 << cell) + (idx % 8 // (1 << cell) << (cell + 1))
                true = setup(
                    env,
                    archive,
                    rng,
                    cell,
                    site,
                    code,
                    face,
                    mask,
                    (idx // 8 + idx) % 4,
                )
                shift = torch.tensor([[true + noise]], dtype=torch.float32)
                moves = proposal(m, code, site, shift, keys)
                for u in np.clip(moves, *env.model.actuator_ctrlrange.T):
                    env.step(u, render=False, telemetry=False)
                for _ in range(12):
                    env.advance(telemetry=False)
                win, stats = measure(env, cell, site, face, 0)
                safe = all(
                    measure(env, j, site, 0, 0)[0] for j in range(4) if mask & (1 << j)
                )
                rows.append(
                    [
                        i,
                        code,
                        cell,
                        mask,
                        *site,
                        true,
                        noise,
                        *stats,
                        win,
                        safe,
                        safe and win,
                    ]
                )
                if i % 96 == 95:
                    print(i + 1, "placements", flush=True)
                    np.save(dest.with_suffix(".tmp.npy"), rows)
    finally:
        env.close()
    records = np.asarray(rows)
    dest.with_suffix(".tmp.npy").rename(dest)
    for code in CODES:
        y = records[records[:, 1] == code]
        print(
            code,
            int(y[:, -1].sum()),
            "/",
            len(y),
            "safe",
            int(y[:, -2].sum()),
            "median error",
            np.median(y[:, 8:10], axis=0).round(2),
            "mm",
        )
    return records


if __name__ == "__main__":
    run()
