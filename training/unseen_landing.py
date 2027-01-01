"""Measure motor proposals offline on paired placements with and without a neighbour."""

import numpy as np
import torch

from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.closed_outcome import proposal, setup
from training.float_teacher import BOUNDS, measure
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS


@torch.inference_mode()
def run(dev=False):
    seed = 7952106 if dev else 593872
    prepare()
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    m = load(MODELS / "u07.pt").act
    keys = torch.tensor(np.load("data/closed/attention.npy")[-130:, 0]).long()
    rows = []
    try:
        with np.load("data/D048.npz" if dev else "data/D040.npz") as archive:
            for i in range(96):
                rng = np.random.default_rng([seed, i])
                code = (14, 16, 17)[i % 3]
                site = rng.uniform(*BOUNDS)
                face = int(rng.integers(6))
                base = int(rng.integers(2)) * 4 + int(rng.integers(2))
                noise = rng.normal(0, 0.65)
                for k in [0, 8]:
                    mask = k + base
                    true = setup(
                        env,
                        archive,
                        np.random.default_rng([seed, i, 8]),
                        1,
                        site,
                        code,
                        face,
                        mask,
                        (i // 3) % 4,
                    )
                    x = torch.tensor([[true + noise]], dtype=torch.float32)
                    moves = proposal(m, code, site, x, keys)
                    for u in np.clip(moves, *env.model.actuator_ctrlrange.T):
                        env.step(u, render=False, telemetry=False)
                    for _ in range(12):
                        env.advance(telemetry=False)
                    win, stats = measure(env, 1, site, face, 0)
                    safe = all(
                        measure(env, j, site, 0, 0)[0]
                        for j in (0, 2, 3)
                        if mask & (1 << j)
                    )
                    rows.append(
                        [
                            i,
                            code,
                            k,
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
                if i % 24 == 23:
                    print(i + 1, "pairs", flush=True)
    finally:
        env.close()
    records = np.asarray(rows)
    np.save(DATA / ("landing-dev.npy" if dev else "landing.npy"), records)
    for code in (14, 16, 17):
        for k in [0, 8]:
            y = records[(records[:, 1] == code) & (records[:, 2] == k)]
            print(
                code,
                k,
                "success",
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
